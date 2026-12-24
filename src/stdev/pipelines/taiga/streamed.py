"""Tile the full transformer and keep its wide intermediate maps in host memory."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.flux2.model import SourceEncoder, TransformerBlock
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.partial import run_block
from stdev.pipelines.taiga.readout import readout
from stdev.pipelines.taiga.tiles import window_margin
from stdev.pipelines.taiga.transport import Transport


def row_bytes(tokens: Tensor) -> int:
    """Return the pitch of a dense-row [B,H,W,D] view in bytes."""
    if tokens.ndim != 4 or min(tokens.shape) < 1 or tokens.layout != torch.strided:
        raise ValueError("Expected a nonempty strided feature image")
    batch, rows, columns, channels = tokens.shape
    stride, pitch, column, lane = tokens.stride()
    if lane != 1 or column != channels or pitch < columns * channels:
        raise ValueError("A transfer row must be contiguous")
    if batch > 1 and stride < pitch * (rows - 1) + columns * channels:
        raise ValueError("Overlapping token images")
    return pitch * tokens.element_size()


def transfer(target: Tensor, source: Tensor) -> None:
    """Queue a rectangular [B,H,W,D] copy on the current stream.

    Both tensors have the same floating dtype and shape. One is a pinned
    CPU view and the other is on CUDA. The caller owns the host buffers
    until every scheduled operation finishes.
    """
    if (
        source.dtype != target.dtype
        or source.shape != target.shape
        or not source.is_floating_point()
    ):
        raise ValueError("Source and destination must match")
    device, host = (target, source) if target.is_cuda else (source, target)
    if not device.is_cuda or host.device.type != "cpu" or not host.is_pinned():
        raise ValueError("Use one CUDA tensor and one pinned CPU tensor")
    destination_step = row_bytes(target)
    source_step = row_bytes(source)
    batch, height, width, channels = target.shape
    from cuda.bindings import runtime

    kinds = runtime.cudaMemcpyKind
    kind = kinds.cudaMemcpyHostToDevice if target.is_cuda else kinds.cudaMemcpyDeviceToHost
    stream = torch.cuda.current_stream(device.device).cuda_stream
    for frame in range(batch):
        (status,) = runtime.cudaMemcpy2DAsync(
            target[frame].data_ptr(),
            destination_step,
            source[frame].data_ptr(),
            source_step,
            width * channels * target.element_size(),
            height,
            kind,
            stream,
        )
        if status != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA token transfer failed with {status}")


@dataclass(frozen=True)
class Region:
    """An aligned half-open rectangle at stride eight."""

    top: int
    left: int
    bottom: int
    right: int

    def extend(self, cells: int, height: int, width: int) -> "Region":
        return Region(
            max(0, self.top - cells),
            max(0, self.left - cells),
            min(height, self.bottom + cells),
            min(width, self.right + cells),
        )

    def within(self, outer: "Region") -> tuple[slice, slice]:
        """Map the region to its local coordinates inside the outer rectangle."""
        return slice(self.top - outer.top, self.bottom - outer.top), slice(
            self.left - outer.left, self.right - outer.left
        )

    def axes(self, scale: int = 1) -> tuple[slice, slice]:
        return slice(self.top // scale, self.bottom // scale), slice(
            self.left // scale, self.right // scale
        )


def grid(height: int, width: int, extent: int) -> Iterator[Region]:
    for top in range(0, height, extent):
        for left in range(0, width, extent):
            yield Region(top, left, min(height, top + extent), min(width, left + extent))


def project(
    module: SourceEncoder,
    stem: nn.Conv2d,
    base: Tensor,
    state: Tensor,
    context: Tensor,
    region: Region,
) -> Tensor:
    """Project the stride-eight region and pad only at the true frame edges.

    args:
        base: aligned [B,32,h,w] standardized codes
        state: current FP32 [B,32,h,w] residual
        context: normalized global [B,K,h/2,w/2] features before upsampling
        region: stride-eight area inside the window-padded frame
    returns:
        tokens: [B,rows,columns,D] including replicated window padding where required
    """
    height, width = base.shape[-2:]
    support = region.extend(2, height, width)
    y, x = support.axes(2)
    device = stem.weight.device
    local = context[:, :, y, x].contiguous(memory_format=torch.channels_last)
    coarse = module.upsample(local.to(device))
    shared = module.output(functional.pixel_shuffle(coarse, 2))
    y, x = support.axes()
    inputs = torch.cat((state[:, :, y, x].to(base.dtype), base[:, :, y, x]), dim=1)
    hidden = stem(inputs.contiguous(memory_format=torch.channels_last).to(device)) + shared
    y, x = region.within(support)
    features = hidden[:, :, y, x]
    if region.bottom > height or region.right > width:
        features = functional.pad(
            features,
            (0, max(0, region.right - width), 0, max(0, region.bottom - height)),
            mode="replicate",
        )
    return features.movedim(1, -1).contiguous()


def transform(
    tokens: Tensor,
    blocks: Sequence[TransformerBlock],
    condition: Tensor | None,
    center: Region,
    areas: Sequence[Region],
) -> Tensor:
    """A [B,h,w,D] input including the initial halo to the retained center, with optional [B,K] condition."""
    previous = areas[0]
    for block, area in zip(blocks, areas, strict=True):
        if area != previous:
            y, x = area.within(previous)
            tokens = tokens[:, y, x].contiguous()
        tokens = run_block(block, tokens, condition)
        previous = area
    y, x = center.within(previous)
    return tokens[:, y, x].contiguous()


class StripedVelocity:
    """Share the same coarse field and two host workspaces over all solver calls."""

    def __init__(
        self,
        model: Bridge | Transport,
        base: Tensor,
        context: Tensor,
        core: int,
        group: int = 4,
        pinned: bool = False,
    ) -> None:
        """Stride-eight base [B,32,h,w], context [B,K,h/2,w/2] and tile center width in pixels."""
        if core < 64 or core % 64 or group < 1:
            raise ValueError((core, group))
        self.model = model
        self.base = base
        self.context = context
        if isinstance(model, Bridge):
            self.blocks = model.blocks
            self.encoder = model.context
            self.stem = model.start
        else:
            self.blocks = model.predictor.blocks
            self.encoder = model.predictor.source_encoder
            self.stem = model.predictor.input_conv
        self.height, self.width = base.shape[2:]
        if not getattr(model, "mask_partial", False):
            self.height = (self.height + 7) // 8 * 8
            self.width = (self.width + 7) // 8 * 8
        self.extent = core // 8
        self.group = group
        self.device = self.stem.weight.device
        if pinned and self.device.type != "cuda":
            raise ValueError("Pinned transfer needs a CUDA decoder")
        self.pinned = pinned
        count = min(2, (len(self.blocks) - 1) // group)
        shape = (len(base), self.height, self.width, self.stem.out_channels)
        self.host = [
            torch.empty(shape, device="cpu", dtype=base.dtype, pin_memory=pinned)
            for _ in range(count)
        ]

    def __call__(self, state: Tensor, time: Tensor | None = None) -> Tensor:
        """State [B,32,h,w] and optional [B] times to FP32 velocity and features [B,32+D,h,w]."""
        condition = None
        model = self.model
        if isinstance(model, Transport):
            if time is None:
                raise ValueError("Time required for a flow step")
            time = time.to(self.device)
            empty = torch.zeros_like(time)
            condition = model.predictor.conditioning(time, empty, empty.bool())
            offset, scale = model.predictor.output_modulation(condition)[:, None, None].chunk(2, -1)
        channels = model.end.out_features if isinstance(model, Bridge) else 32
        result = torch.empty(
            (len(state), channels, *state.shape[-2:]),
            dtype=torch.float32,
            device=state.device,
            memory_format=torch.channels_last,
        )
        rows, columns = self.height, self.width
        for index in range(0, len(self.blocks), self.group):
            blocks = self.blocks[index : index + self.group]
            shifts = [block.shift for block in blocks]
            margins = [window_margin(shifts[i:]) for i in range(len(blocks))]
            final = index + self.group >= len(self.blocks)
            for center in grid(rows, columns, self.extent):
                areas = [center.extend(margin, rows, columns) for margin in margins]
                if not index:
                    hidden = project(
                        self.encoder, self.stem, self.base, state, self.context, areas[0]
                    )
                else:
                    y, x = areas[0].axes()
                    storage = self.host[(index // self.group - 1) % 2]
                    region = storage[:, y, x]
                    if self.pinned:
                        hidden = torch.empty(region.shape, device=self.device, dtype=region.dtype)
                        transfer(hidden, region)
                    else:
                        hidden = region.to(self.device, memory_format=torch.contiguous_format)
                values = transform(hidden, blocks, condition, center, areas)
                del hidden
                y, x = center.axes()
                if final:
                    output = result[:, :, y, x]
                    values = values[:, : output.shape[2], : output.shape[3]]
                    if isinstance(model, Bridge):
                        projected = model.end(model.norm(values))
                    else:
                        normalized = model.predictor.output_norm(values) * (1 + scale) + offset
                        projected = model.predictor.output(normalized)
                    output.copy_(projected.movedim(-1, 1))
                    del projected
                else:
                    destination = self.host[(index // self.group) % 2][:, y, x]
                    if self.pinned:
                        transfer(destination, values)
                    else:
                        destination.copy_(values)
                del values
        return result


@torch.inference_mode()
def decode_streamed(
    model: Bridge | Transport,
    codes: Tensor,
    core: int,
    destination: torch.device | str | None,
    noise: Tensor | None = None,
    *,
    group: int = 4,
    pinned: bool = False,
    host_state: bool = False,
) -> Tensor:
    """Decode a stochastic model with the large hidden maps on the CPU.

    args:
        codes: normalized H3 [B,24,H/16,W/16] or FLUX.2 [B,32,H/8,W/8] means
        core: positive tile center width in pixels, a multiple of 64
        destination: output device
        noise: optional pre-scaled [B,32,H/8,W/8] FP32 noise shared over tiles
        group: number of consecutive transformer blocks before a host transfer
        pinned: use page-locked host buffers with asynchronous 2D CUDA transfers
        host_state: keep the full spatial condition and solver state in CPU RAM
    returns:
        pixels: [B,3,H,W] unclipped FP32 nominal unit RGB
    """
    device = model.align.weight.device
    inputs = codes.to(
        device="cpu" if host_state else device,
        dtype=model.align.weight.dtype,
        memory_format=torch.channels_last,
    )
    if host_state:
        from stdev.pipelines.taiga.host import prepare

        encoder = model.context if isinstance(model, Bridge) else model.predictor.source_encoder
        base, context = prepare(encoder, model.align, inputs, model.stride, core)
        if noise is not None:
            noise = noise.cpu()
    elif isinstance(model, Bridge):
        context = model.condition(inputs)
        base = model.align(inputs)
        if model.stride == 16:
            base = functional.pixel_shuffle(base, 2)
    else:
        context = model.context(inputs)
        base = model.base(inputs)
    if isinstance(model, Bridge) and model.frame_affine is not None:
        base = model.correct_base(base, inputs)
    if noise is None:
        noise = (
            torch.randn(base.shape, device=base.device, dtype=torch.float32) * model.noise
            if model.noise
            else torch.zeros_like(base, dtype=torch.float32)
        )
    predictor = StripedVelocity(model, base, context, core, group, pinned)
    with torch.cuda.device_of(model.align.weight):
        try:
            if isinstance(model, Bridge):
                velocity = predictor(noise)
                raw = model.readout_inputs(inputs, base, noise, velocity)
                del velocity
            else:
                raw = model.readout_inputs(
                    inputs, model.sample(base, context, noise, predict=predictor)
                )
        finally:
            if pinned:
                torch.cuda.current_stream(device).synchronize()
    del predictor, context, inputs, base, noise
    target = device if destination is None else destination
    return readout(model.rgb, raw.to(dtype=model.align.weight.dtype), core, target)
