"""
Exactly local FLUX.2 small decoder: effective network (fixed affine norms, no attention, widths 32/128/320/320) and its
export into the ComfyUI / diffusers small-decoder layout (96/192/384/384) with anchored GroupNorm groups.

Anchoring: in each GroupNorm group of k channels, the last two are anchors a1 = B - S/2, a2 = -B - S/2 with S the sum of
the group's k-2 content channels. The group mean is then exactly zero and the variance ~2B^2/k independent of content,
so ComfyUI's GroupNorm acts as a fixed per-channel affine map and the decoder has no global dependency.
"""
import torch
from decoder import FullDecoder, ResnetBlock, StatsNorm
from torch import nn

FULL_WIDTHS = (96, 192, 384, 384)
GROUPS = 32


def effective_width(full: int) -> int:
    return GROUPS * (full // GROUPS - 2)


def content_indices(full: int) -> torch.Tensor:
    k = full // GROUPS
    return torch.tensor([g * k + j for g in range(GROUPS) for j in range(k - 2)])


class AffineNorm(nn.Module):
    """Fixed per-channel affine map that replaces a GroupNorm (what an anchored GroupNorm computes)."""

    def __init__(self, channels: int, name: str) -> None:
        super().__init__()
        self.name = name
        self.scale = nn.Parameter(torch.ones(channels))
        self.shift = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale[None, :, None, None].to(x.dtype) + self.shift[None, :, None, None].to(x.dtype)


def build_local_decoder(full_width: bool = False) -> FullDecoder:
    model = FullDecoder(FULL_WIDTHS if full_width else tuple(effective_width(w) for w in FULL_WIDTHS))
    replace = [(name, module) for name, module in model.named_modules() if isinstance(module, StatsNorm)]
    for name, module in replace:
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], AffineNorm(module.num_channels, module.name))
    model.decoder.mid_block.attentions[0].enabled = False
    return model


def conv_roles(model: FullDecoder) -> list[tuple[str, str, str, bool]]:
    """(conv parameter prefix, input tensor id, output tensor id, creates output) for every conv of the decoder."""
    roles = [("decoder.conv_in", "latent", "s_mid", True)]
    stream = "s_mid"
    names = [("mid_block.resnets.0", None), ("mid_block.resnets.1", None)]
    for level in range(4):
        for i in range(3):
            names.append((f"up_blocks.{level}.resnets.{i}", None))
        if level < 3:
            names.append((f"up_blocks.{level}.upsamplers.0", "up"))
    for name, kind in names:
        prefix = f"decoder.{name}"
        if kind == "up":
            new = f"s_after_{name}"
            roles.append((f"{prefix}.conv", stream, new, True))
            stream = new
            continue
        block: ResnetBlock = model.get_submodule(prefix)
        hidden = f"h_{name}"
        roles.append((f"{prefix}.conv1", stream, hidden, True))
        if block.conv_shortcut is not None:
            new = f"s_after_{name}"
            roles.append((f"{prefix}.conv_shortcut", stream, new, True))
            roles.append((f"{prefix}.conv2", hidden, new, False))
            stream = new
        else:
            roles.append((f"{prefix}.conv2", hidden, stream, False))
    roles.append(("decoder.conv_out", stream, "pixels", True))
    return roles


def norm_tensors(model: FullDecoder) -> dict[str, str]:
    """GroupNorm parameter prefix -> tensor id it normalizes."""
    result = {}
    roles = conv_roles(model)
    for prefix, source, target, _ in roles:
        if prefix.endswith("conv1"):
            result[prefix.replace("conv1", "norm1")] = source
        if prefix.endswith("conv2"):
            result[prefix.replace("conv2", "norm2")] = source
        if prefix == "decoder.conv_out":
            result["decoder.conv_norm_out"] = source
    result["decoder.mid_block.attentions.0.group_norm"] = "s_mid"
    return result


def tensor_widths(model: FullDecoder, full: bool) -> dict[str, int]:
    widths = {"latent": 32, "pixels": 3}
    for prefix, source, target, _ in conv_roles(model):
        conv = model.get_submodule(prefix)
        widths[target] = conv.out_channels
    if full:
        mapping = {effective_width(w): w for w in FULL_WIDTHS}
        widths = {k: (mapping.get(v, v) if k not in ("latent", "pixels") else v) for k, v in widths.items()}
    return widths


@torch.no_grad()
def export_comfy(model: FullDecoder, original_state: dict[str, torch.Tensor], anchor_scale: dict[str, float],
                 content_energy: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Builds the ComfyUI file (diffusers layout, small-decoder shapes) of an effective local decoder.
    anchor_scale: tensor id -> B; content_energy: tensor id -> [32] typical per-group E[S^2/2 + sum x_c^2] (full layout).
    """
    state = {k: v.clone() for k, v in original_state.items() if not k.startswith("decoder.")}
    effective = model.state_dict()
    state["post_quant_conv.weight"] = effective["post_quant_conv.weight"].float()
    state["post_quant_conv.bias"] = effective["post_quant_conv.bias"].float()
    widths = tensor_widths(model, full=True)

    def index(tensor: str) -> torch.Tensor:
        if tensor in ("latent", "pixels"):
            return torch.arange(widths[tensor])
        return content_indices(widths[tensor])

    for prefix, source, target, creates in conv_roles(model):
        w_eff = effective[f"{prefix}.weight"].float()
        b_eff = effective[f"{prefix}.bias"].float()
        out_full, in_full = widths[target], widths[source]
        weight = torch.zeros(out_full, in_full, *w_eff.shape[2:])
        bias = torch.zeros(out_full)
        out_index, in_index = index(target), index(source)
        weight[out_index[:, None], in_index[None, :]] = w_eff
        bias[out_index] = b_eff
        if target != "pixels":
            k = out_full // GROUPS
            for g in range(GROUPS):
                rows = slice(g * k, g * k + k - 2)
                half_weight = -0.5 * weight[rows].sum(0)
                half_bias = -0.5 * bias[rows].sum(0)
                for anchor, sign in ((g * k + k - 2, 1.0), (g * k + k - 1, -1.0)):
                    weight[anchor] = half_weight
                    bias[anchor] = half_bias + (sign * anchor_scale[target] if creates else 0.0)
        state[f"{prefix}.weight"] = weight
        state[f"{prefix}.bias"] = bias
    for prefix, tensor in norm_tensors(model).items():
        full = widths[tensor]
        k = full // GROUPS
        gamma = torch.zeros(full)
        beta = torch.zeros(full)
        if prefix.endswith("group_norm"):
            state[f"{prefix}.weight"] = gamma
            state[f"{prefix}.bias"] = beta
            continue
        sigma = torch.sqrt((2 * anchor_scale[tensor] ** 2 + content_energy[tensor]) / k + 1e-6)
        content = content_indices(full)
        gamma[content] = effective[f"{prefix}.scale"].float() * sigma.repeat_interleave(k - 2)
        beta[content] = effective[f"{prefix}.shift"].float()
        state[f"{prefix}.weight"] = gamma
        state[f"{prefix}.bias"] = beta
    attention = "decoder.mid_block.attentions.0"
    for name in ("to_q", "to_k", "to_v", "to_out.0"):
        state[f"{attention}.{name}.weight"] = torch.zeros(384, 384)
        state[f"{attention}.{name}.bias"] = torch.zeros(384)
    return state


@torch.no_grad()
def calibrate_anchors(model: FullDecoder, latents: list[torch.Tensor], ratio: float = 128.0) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """B per tensor (ratio x max content rms over its norm inputs) and typical per-group content energy (full layout)."""
    norm_map = norm_tensors(model)
    rms: dict[str, float] = {}
    energy: dict[str, list[torch.Tensor]] = {}
    handles = []
    for prefix, tensor in norm_map.items():
        if prefix.endswith("group_norm"):
            continue
        module = model.get_submodule(prefix.replace("decoder.", "decoder.", 1))

        def hook(m, inputs, output, tensor=tensor):
            x = inputs[0].float()
            c = x.shape[1]
            per_group = x.view(x.shape[0], GROUPS, c // GROUPS, -1)
            s = per_group.sum(2)
            e = (s.pow(2) / 2 + per_group.pow(2).sum(2)).mean((0, 2))
            rms[tensor] = max(rms.get(tensor, 0.0), x.pow(2).mean().sqrt().item())
            energy.setdefault(tensor, []).append(e.cpu())
        handles.append(module.register_forward_hook(hook))
    for latent in latents:
        model(latent)
    for h in handles:
        h.remove()
    scales = {t: float(2 ** round(torch.log2(torch.tensor(ratio * r)).item())) for t, r in rms.items()}
    return scales, {t: torch.stack(v).mean(0) for t, v in energy.items()}


@torch.no_grad()
def init_from_original(local: FullDecoder, original: FullDecoder, average_stats: dict[str, list[torch.Tensor]],
                       latents: list[torch.Tensor]) -> None:
    """Keeps the most used channels of every tensor and folds dataset-average GroupNorm statistics into fixed affine norms."""
    roles = conv_roles(original)
    energy: dict[str, torch.Tensor] = {}
    handles = []
    for prefix, source, target, _ in roles:
        conv = original.get_submodule(prefix)

        def hook(m, inputs, output, source=source):
            x = inputs[0].float()
            column = m.weight.float().pow(2).sum(dim=(0, 2, 3))
            e = x.pow(2).mean(dim=(0, 2, 3)) * column
            energy[source] = energy.get(source, 0) + e
        handles.append(conv.register_forward_hook(hook))
    for latent in latents:
        original(latent)
    for h in handles:
        h.remove()
    widths = tensor_widths(local, full=False)
    selection = {"latent": torch.arange(32), "pixels": torch.arange(3)}
    for tensor, e in energy.items():
        if tensor not in selection:
            selection[tensor] = e.topk(widths[tensor]).indices.sort().values.cpu()
    for prefix, source, target, _ in roles:
        if target not in selection:
            selection[target] = torch.arange(widths[target])
    original_state = original.state_dict()
    local_state = local.state_dict()
    local_state["post_quant_conv.weight"].copy_(original_state["post_quant_conv.weight"])
    local_state["post_quant_conv.bias"].copy_(original_state["post_quant_conv.bias"])
    local_state["bn_mean"].copy_(original_state["bn_mean"])
    local_state["bn_var"].copy_(original_state["bn_var"])
    for prefix, source, target, _ in roles:
        w = original_state[f"{prefix}.weight"].cpu()
        local_state[f"{prefix}.weight"].copy_(w[selection[target]][:, selection[source]])
        local_state[f"{prefix}.bias"].copy_(original_state[f"{prefix}.bias"].cpu()[selection[target]])
    names = {n.name: n for n in original.decoder.norms()}
    for prefix, tensor in norm_tensors(local).items():
        if prefix.endswith("group_norm"):
            continue
        module = original.get_submodule(prefix)
        mean, var = average_stats[module.name]
        k = module.num_channels // GROUPS
        mean = mean.view(-1).repeat_interleave(k).cpu()
        std = torch.sqrt(var.view(-1) + 1e-6).repeat_interleave(k).cpu()
        gamma, beta = module.weight.cpu(), module.bias.cpu()
        sel = selection[tensor]
        local_state[f"{prefix}.scale"].copy_((gamma / std)[sel])
        local_state[f"{prefix}.shift"].copy_((beta - gamma * mean / std)[sel])
    del names
    local.load_state_dict(local_state)
