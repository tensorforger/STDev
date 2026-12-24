"""Specialize subpixel projection for warmed single-image inference."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.direct import Direct


@triton.jit
def rearrange(
    input_pointer: tl.tensor,
    output_pointer: tl.tensor,
    size: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    scale: tl.constexpr,
    rgb: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Move [B,H,W,scale,scale,C] to [B,H*scale,W*scale,C] and apply SiLU or unit-range rescaling."""
    output = tl.program_id(0) * block + tl.arange(0, block)
    position = output // (scale * channels)
    row = position // width
    input_index = (
        (row // scale * width + position % width) * scale + row % scale
    ) * scale * channels + output % (scale * channels)
    values = tl.load(input_pointer + input_index, mask=output < size, other=0).to(tl.float32)
    if rgb:
        values = 0.5 * values + 0.5
    else:
        values = values / (1.0 + tl.exp(-values))
    tl.store(output_pointer + output, values, mask=output < size)


class Project(nn.Module):
    """Reorder convolution output groups before deployment, with phases contiguous per output row."""

    def __init__(self, original: nn.Conv2d, scale: int, rgb: bool = False) -> None:
        super().__init__()
        self.scale = scale
        self.rgb = rgb
        channels = original.out_channels // (scale * scale)
        indices = torch.arange(original.out_channels, device=original.weight.device)
        indices = indices.reshape(channels, scale * scale).T.flatten()
        self.register_buffer(
            "weight", original.weight[indices].contiguous(memory_format=torch.channels_last)
        )
        self.register_buffer("bias", original.bias[indices].contiguous())

    def forward(self, hidden: Tensor) -> Tensor:
        """[B,D,H,W] to post-activation [B,C,H*scale,W*scale] or float32 RGB in nominal [0,1]."""
        values = torch.nn.functional.conv2d(hidden, self.weight, self.bias, padding=1)
        if not values.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("Expected contiguous NHWC from the projection")
        batch, features, height, width = values.shape
        channels = features // self.scale**2
        shape = (batch, channels, height * self.scale, width * self.scale)
        result = torch.empty(
            shape,
            device=values.device,
            dtype=torch.float32 if self.rgb else values.dtype,
            memory_format=torch.channels_last,
        )
        block = 1024
        rearrange[(triton.cdiv(values.numel(), block),)](
            values, result, values.numel(), width, channels, self.scale, self.rgb, block
        )
        return result


class FastPreview(nn.Module):
    """Operate on frozen preview weights. The public decoder keeps the original parameter order."""

    def __init__(self, model: Direct) -> None:
        super().__init__()
        if getattr(model, "kind", "") != "preview":
            raise ValueError("This optimization is specific to previews")
        if not model.stem[0].weight.is_cuda:
            raise ValueError("FastPreview requires CUDA")
        self.model = model
        self.coarse = getattr(model, "coarse", nn.Identity())
        self.detail = getattr(model, "detail", nn.Identity())
        self.fine_blocks = getattr(model, "fine_blocks", nn.Identity())
        self.direct = getattr(model, "direct", False)
        self.packed = getattr(model, "packed", False)
        if self.packed:
            self.output = Project(model.head[0], 8, True)
            return
        self.middle = Project(model.upsample[0], 2)
        if self.direct:
            self.output = Project(model.head[0], 4, True)
        else:
            self.fine = Project(model.upsample[3], 2)
            self.output = Project(model.upsample[6], 2, True)

    def forward(self, codes: Tensor) -> Tensor:
        """[B,C,h,w] normalized means to [B,3,H,W] unclipped FP32 RGB."""
        model = self.model
        inputs = codes.to(dtype=model.stem[0].weight.dtype, memory_format=torch.channels_last)
        gain, bias = model.context(inputs).chunk(2, 1)
        hidden = model.stem(inputs)
        if getattr(model, "native", None) is not None:
            hidden = hidden + model.native(inputs)
        hidden = torch.addcmul(bias, hidden, 1 + gain)
        hidden = model.trunk(self.coarse(hidden))
        if self.packed:
            return self.output(hidden)
        partial = self.detail(self.middle(hidden))
        if self.direct:
            return self.output(partial)
        return self.output(self.fine_blocks(self.fine(partial)))
