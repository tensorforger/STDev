"""
Glitch tests for the multi-step H3 -> FLUX.2 translators (base h3_translator_v1 and the four 30 min fine-tunes):
- spots: whole image translation of the latents with the labelled glitch spots; contact sheets (H3 decode | models)
  and a latent spot excess (16 px pooled error against the FLUX.2 encoded H3 decode, spot window minus ring)
- real: colour error tails against the FLUX.2 oracle decode on real photos (cached by residual_distributions.py),
  rate of large errors per MP and the failure rate as a function of the base colour error

usage: python teacher_eval.py spots | real [AXIS_COUNT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from colour_analysis import THRESHOLDS, conditional_failure, flatness, pooled_lab  # noqa: E402
from common import decode, encode, load_latent, load_vae  # noqa: E402
from evaluation import contact_sheet  # noqa: E402
from harness import to_comfy_flux  # noqa: E402
from residual_distributions import TEMPORARY, linear_base  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from steppe.latent_spaces import FLUX_2  # noqa: E402

from stdev.comfy_nodes.h3_image.sampling import (  # noqa: E402
    TranslateSettings,
    pad_to_window_grid,
    sample_translation,
)
from stdev.pipelines.flux2.model import ModelConfig  # noqa: E402
from stdev.pipelines.h3_translator.model import H3TranslatorTransformer  # noqa: E402

MODEL_DIRECTORY = Path("/home/user/comfyui/outputs/exports")
MODELS = {
    "base": "h3_image_h3_translator_v1_raw_step000050590.safetensors",
    "resolutions": "h3_image_h3_ft_resolutions_raw_step000002205.safetensors",
    "input_noise": "h3_image_h3_ft_input_noise_raw_step000001611.safetensors",
    "mlp_base": "h3_image_h3_ft_mlp_base_raw_step000001616.safetensors",
    "random_init": "h3_image_h3_ft_random_init_raw_step000001617.safetensors",
}
SETTINGS = TranslateSettings(steps=30, cfg=1.0, hff=0.9, negative_hff=None, shift=2.0, noise_scale=1.0, seed=4)
RADIUS = 4


def load_teacher(name: str) -> H3TranslatorTransformer:
    path = MODEL_DIRECTORY / MODELS[name]
    with safe_open(str(path), "pt") as file:
        config = json.loads(file.metadata()["model_config"])
    config["residual_std"] = tuple(config["residual_std"])
    weights = load_file(str(path))
    model = H3TranslatorTransformer(ModelConfig(**config), (0.0,) * 32)
    model.load_state_dict(weights)
    model = model.to(torch.bfloat16).eval().requires_grad_(False)
    for buffer_name, _ in list(model.named_buffers()):
        if buffer_name in weights:
            owner_name, _, attribute = buffer_name.rpartition(".")
            setattr(model.get_submodule(owner_name) if owner_name else model, attribute, weights[buffer_name].float())
    return model.cuda()


@torch.no_grad()
def translate(model: H3TranslatorTransformer, latents: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents: [1, 24, h, w] or [1, 24, 1, h, w], H3 latents (ComfyUI layout, normalized)
    returns:
        latents: [1, 32, 2h, 2w], FLUX.2 model space, on the CPU
    """
    if latents.ndim == 5:
        latents = latents[:, :, 0]
    height, width = latents.shape[-2:]
    source = pad_to_window_grid(latents.cuda().float())
    return sample_translation(model, source, SETTINGS, SETTINGS.seed, lambda: None)[
        :, :, : 2 * height, : 2 * width
    ].cpu()


def spots() -> None:
    labels = json.load(open("labels_dev.json")) + json.load(open("labels_heldout.json"))
    by_latent: dict[str, list] = {}
    for label in labels:
        by_latent.setdefault(label["latent"], []).append(label)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae.safetensors")
    small_vae = load_vae("flux2-vae_small.safetensors")
    references, targets, outputs = {}, {}, {name: {} for name in MODELS}
    for path in by_latent:
        latents = load_latent(Path(path))
        references[path] = decode(h3_vae, latents)
        targets[path] = FLUX_2.normalize(encode(flux_vae, references[path]))[:, :, 0]
    for name in MODELS:
        model = load_teacher(name)
        for path in by_latent:
            outputs[name][path] = translate(model, load_latent(Path(path)))
        del model
        torch.cuda.empty_cache()
        print("translated", name, flush=True)
    rows, scores = [], {name: {} for name in MODELS}
    for path, entries in by_latent.items():
        images = {name: decode(small_vae, to_comfy_flux(outputs[name][path])) for name in MODELS}
        for name in MODELS:
            error = functional.avg_pool2d(outputs[name][path] - targets[path], 2).norm(dim=1)[0]  # [h, w]
            for label in entries:
                row, column = label["row"], label["column"]
                spot = error[row - 1 : row + 2, column - 1 : column + 2]
                ring = torch.cat(
                    [
                        error[row - 5 : row + 6, column - 5 : column - 2].flatten(),
                        error[row - 5 : row + 6, column + 3 : column + 6].flatten(),
                        error[row - 5 : row - 2, column - 2 : column + 3].flatten(),
                        error[row + 3 : row + 6, column - 2 : column + 3].flatten(),
                    ]
                )
                scores[name][label["name"]] = round(float(spot.pow(2).sum() - spot.numel() * ring.pow(2).mean()), 1)
        for label in entries:
            row, column = label["row"], label["column"]
            window = (
                slice(max(0, row - RADIUS) * 16, (row + RADIUS + 1) * 16),
                slice(max(0, column - RADIUS) * 16, (column + RADIUS + 1) * 16),
            )
            rows.append([references[path][window]] + [images[name][window] for name in MODELS])
    contact_sheet(rows, TEMPORARY / "teacher_spots.png")
    names = [label["name"] for label in labels]
    print("spot excess (lower is better; dev = first 6, held-out = last 6):")
    print(f"{'':14s}" + "".join(f"{name:>13s}" for name in names))
    for name in MODELS:
        print(
            f"{name:14s}"
            + "".join(f"{scores[name][label]:>13}" for label in names)
            + f"   sum {sum(scores[name].values()):8.1f}"
        )
    print("sheet columns: H3 decode |", " | ".join(MODELS))
    json.dump(scores, open(TEMPORARY / "teacher_spot_scores.json", "w"), indent=1)


def real(axis_count: int) -> None:
    data = torch.load(TEMPORARY / "residual_sets.pt")
    buffers = data["translator_buffers"]
    vae = load_vae("flux2-vae_small.safetensors")
    groups = {
        "axis_1024": data["samples"]["axis_1024"][:axis_count],
        "photos_1mp": data["samples"]["photos_1mp"],
        "photos_4mp": data["samples"]["photos_4mp"],
    }
    references, base_errors, details, megapixels = {}, {}, {}, {}
    for group, samples in groups.items():
        references[group], base_errors[group], details[group] = [], [], []
        megapixels[group] = 0.0
        for sample in samples:
            oracle = decode(vae, to_comfy_flux(sample["x_flux"].float()))
            references[group].append(pooled_lab(oracle))
            base = decode(vae, to_comfy_flux(linear_base(sample["h3_mode"], buffers) + buffers["residual_mean"]))
            base_errors[group].append((pooled_lab(base) - references[group][-1]).norm(dim=0))
            details[group].append(flatness(oracle))
            megapixels[group] += oracle.shape[0] * oracle.shape[1] / 1e6
    report = {}
    for name in MODELS:
        model = load_teacher(name)
        report[name] = {}
        for group, samples in groups.items():
            errors = []
            for index, sample in enumerate(samples):
                image = decode(vae, to_comfy_flux(translate(model, sample["h3_mode"].float())))
                errors.append((pooled_lab(image) - references[group][index]).norm(dim=0))
            values = torch.cat([error.flatten() for error in errors])
            detail = torch.cat([value.flatten() for value in details[group]])
            flat = detail <= detail.quantile(0.3)
            entry = {
                "mean": round(float(values.mean()), 3),
                "p99_9": round(float(values.quantile(0.999)), 2),
                "p99_9_flat": round(float(values[flat].quantile(0.999)), 2),
            }
            for threshold in THRESHOLDS:
                entry[f"per_mp_over_{int(threshold)}"] = round(float((values > threshold).sum()) / megapixels[group], 2)
            entry["failure_by_base_error"] = conditional_failure(base_errors[group], errors)
            report[name][group] = entry
            print(
                f"{name:12s} {group:11s} "
                + json.dumps({key: value for key, value in entry.items() if key != "failure_by_base_error"}),
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
    print("\nP(output dE > 6 | base dE bin) x 1e-4:")
    for group in groups:
        bins = [row[0] for row in report["base"][group]["failure_by_base_error"]]
        print(f"  {group}: bins {bins}")
        for name in MODELS:
            print(f"    {name:12s} {[row[2] for row in report[name][group]['failure_by_base_error']]}")
    json.dump(report, open(TEMPORARY / "teacher_real.json", "w"), indent=1)


if __name__ == "__main__":
    with torch.inference_mode():
        if sys.argv[1] == "spots":
            spots()
        else:
            real(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
