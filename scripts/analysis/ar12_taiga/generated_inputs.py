"""Sample native codes from the released image generators without an RGB round trip."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.weights import WEIGHTS_BY_NAME

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "generated"
NAMES = {"h3": "h3_image_generator", "flux": "flux2_klein_4b"}
REVISIONS = {
    "flux": "e7b7dc27f91deacad38e78976d1f2b499d76a294",
    "h3": "8ced60068623def5b74b4d10558117cb61d6482d",
}


@dataclass(frozen=True)
class Scene:
    """An independent prompt with a fixed canvas and sampler seed."""

    name: str
    height: int
    width: int
    seed: int
    prompt: str


SCENES = (
    Scene(
        "portrait",
        1024,
        1024,
        404,
        "Editorial close-up photograph of a 43-year-old female violin maker wearing a green work shirt in her workshop. Her face fills the frame. A tiny silver hoop earring, a few freckles and windblown strands of brown hair, warm indirect side light on her cheek, sharp hazel eyes, smooth dark gray background. Natural skin texture, soft film grain.",
    ),
    Scene(
        "type",
        1024,
        1024,
        7583,
        "A straight-on product photograph of a tall cylindrical pale cream tea tin on a walnut counter. The front label reads “TAIGA” in large dark green serif type, and “PINE TEA” in small letters below, with a delicate engraved pine branch. A small gold line circles the bottom. Soft mint backdrop with a long smooth shadow.",
    ),
    Scene(
        "neon",
        768,
        1344,
        511,
        "Wide nighttime photograph of a rainy tram terminus, nearly black sky, saturated red and cyan neon signs reflected in wet black cobblestones, long straight overhead wires, an adult commuter in a yellow raincoat, deep blue shadows, realistic 35mm lens.",
    ),
    Scene(
        "fog",
        1024,
        1024,
        99281,
        "A minimalist photograph at blue hour. A single black rowing boat on a completely still foggy lake. A pale blue to lavender sky occupying most of the picture blends softly into the horizon, a faint ridge, a tiny peach sun and delicate ripples. Desaturated pastel colors and smooth gradients.",
    ),
    Scene(
        "textile",
        1344,
        768,
        6119,
        "A full-length editorial photograph of a 55-year-old man wearing a crisp houndstooth jacket, a pinstripe shirt, a fine knitted burgundy scarf and a silver wristwatch. He stands in a softly lit slate blue studio. Clearly woven threads, buttons and stitching, one hand resting on a chair.",
    ),
    Scene(
        "canopy",
        1024,
        1024,
        31607,
        "Daylight macro nature photograph. A bright blue dragonfly perches on a wet fern in a mossy forest. Intricate translucent wings with tiny veins set against thousands of green leaves, fine lichen and dewdrops catching hard sunlight, very detailed natural texture.",
    ),
    Scene(
        "linework",
        1024,
        1024,
        100977,
        "Flat-color screen print illustration of a bright orange observatory dome in a snowy pine forest beneath a midnight blue sky, two pale moons, black outlines of different weights, crisp narrow antenna masts, tiny white stars, bold graphic shapes with broad untextured areas. Limited palette.",
    ),
    Scene(
        "masonry",
        832,
        1216,
        2701,
        "Architectural photograph looking obliquely up the rounded facade of a red brick apartment building in Berlin. Sunny afternoon, long rows of white lattice windows and thin wrought iron railings receding in perspective. A striped fabric awning over a bright doorway, deep blue sky.",
    ),
    Scene(
        "silver",
        1024,
        1024,
        314149,
        "A still life photograph of a polished silver teapot, a transparent ribbed glass of water, and white powdered sugar in a shallow ceramic dish on a smooth pale lilac table. Hard white specular highlights, deep mirror reflections and a sunlit lace curtain. Delicate refraction.",
    ),
    Scene(
        "night",
        1024,
        1024,
        11723,
        "Cinematic low-key portrait of a 62-year-old Black man in a charcoal knit turtleneck tuning an upright bass in a jazz club. Close portrait with clear eyes and subtle smile. A dim amber lamp on one side lights his face and hands. Soft almost black shadows in the background.",
    ),
    Scene(
        "paint",
        1216,
        832,
        19021,
        "Original watercolor postcard of a market street in Lisbon, loose red umbrellas, faded blue tiles, small figures walking, climbing ivy and a yellow tram. Edges bloom on visible cold-pressed paper. Sparse dark pen marks and fine white scratches across large washes.",
    ),
    Scene(
        "snow",
        896,
        1152,
        2209,
        "Documentary action photograph of three adult skiers in vivid red and cobalt coats crossing a large field of bright snow in Svalbard. Fine sprays of powder snow, almost white sky with a few pale clouds, very distant mountains, faint shadows and nearly white expanses.",
    ),
)
STRESS = (
    Scene("portrait_large", 2048, 2048, 404, SCENES[0].prompt),
    Scene("fog_large", 1536, 2048, 99281, SCENES[3].prompt),
    Scene("textile_large", 1792, 1152, 6119, SCENES[4].prompt),
    Scene("neon_large", 1152, 1792, 511, SCENES[2].prompt),
)
SUITE = SCENES + STRESS


def metadata(source: str, scene: Scene, device: str) -> dict:
    return dict(
        **asdict(scene),
        source=source,
        generator=WEIGHTS_BY_NAME[NAMES[source]].repo_id,
        revision=REVISIONS[source],
        device=device,
        dtype="bfloat16",
        steps=4 if source == "flux" else 6,
        guidance=1.0 if source == "flux" else None,
        diffusers=version("diffusers"),
        transformers=version("transformers"),
        torch=version("torch"),
    )


def path(source: str, scene: Scene) -> Path:
    return ROOT / source / "latents" / (scene.name + ".safetensors")


def record(
    source: str, scene: Scene, device: str, codes: Tensor, raw: Tensor | None = None
) -> None:
    """Save the actual normalized final NCHW sampler output and the optional raw FLUX.2 VAE input.

    args:
        codes: [1,C,H/s,W/s] floating model coordinates, H3 C=24 s=16, FLUX.2 C=32 s=8
        raw: optional [1,32,H/8,W/8] unnormalized Klein output from the same diffusion call
    """
    channels, stride = (24, 16) if source == "h3" else (32, 8)
    if (
        codes.shape != (1, channels, scene.height // stride, scene.width // stride)
        or not torch.isfinite(codes).all()
    ):
        raise ValueError((scene, codes.shape))
    tensors = dict(codes=codes.detach().float().cpu().contiguous())
    if raw is not None:
        if raw.shape != codes.shape or not torch.isfinite(raw).all():
            raise ValueError("Invalid raw VAE input")
        tensors["raw"] = raw.detach().float().cpu().contiguous()
    info = metadata(source, scene, device)
    out = path(source, scene)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    tmp = out.with_suffix(".tmp")
    save_file(
        tensors, tmp, metadata={"trial": json.dumps(info, sort_keys=True, ensure_ascii=False)}
    )
    tmp.replace(out)
    print(source, scene.name, tuple(codes.shape), float(codes.float().std()), flush=True)


def completed(source: str, scene: Scene) -> dict | None:
    """Require the same sampler, model revision, layout, seed and prompt for reuse."""
    filename = path(source, scene)
    if not filename.exists():
        return None
    with safe_open(filename, framework="pt") as f:
        info = json.loads(f.metadata()["trial"])
        if info != metadata(source, scene, info["device"]):
            raise ValueError(f"Generated input changed for {filename}")
    return dict(**info, sha256=hashlib.sha256(filename.read_bytes()).hexdigest())


@torch.inference_mode()
def klein(scenes: list[Scene], device: str) -> None:
    """Run the four-step distilled model and preserve normalized tokens before VAE denormalization."""
    from diffusers import Flux2KleinPipeline

    directory = WEIGHTS_BY_NAME[NAMES["flux"]].local_directory
    pipe = Flux2KleinPipeline.from_pretrained(
        str(directory), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if not pipe.config.is_distilled:
        raise ValueError("Use the distilled Klein 4B")
    for scene in scenes:
        start = time.monotonic()
        last = []

        def capture(pipeline: object, step: int, time_fraction: Tensor, inputs: dict) -> dict:
            """Retain [1,N,128] image rows at the last scheduler step, leaving the state unchanged."""
            if step == 3:
                last.append(inputs["latents"].detach().clone())
            return {}

        raw = pipe(
            prompt=scene.prompt,
            height=scene.height,
            width=scene.width,
            num_inference_steps=4,
            guidance_scale=1.0,
            output_type="latent",
            generator=torch.Generator(device="cpu").manual_seed(scene.seed),
            callback_on_step_end=capture,
        ).images
        (packed,) = last
        grid = packed.transpose(1, 2).unflatten(2, (scene.height // 16, scene.width // 16))
        codes = functional.pixel_shuffle(grid, 2)
        mean = pipe.vae.bn.running_mean.reshape(1, -1, 1, 1).to(grid)
        std = torch.sqrt(
            pipe.vae.bn.running_var.reshape(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
        ).to(grid)
        torch.testing.assert_close(
            functional.pixel_shuffle(grid * std + mean, 2), raw, rtol=0, atol=0
        )
        record("flux", scene, device, codes, raw)
        print("seconds", round(time.monotonic() - start, 2), flush=True)


def h3_stage(stage: str, device: str) -> object:
    """Load just one part of the native six-step image pipeline to bound host memory."""
    from diffusers import MiniMaxH3ImageBlocks

    directory = WEIGHTS_BY_NAME[NAMES["h3"]].local_directory
    names = {
        "text_encoder": ["text_encoder", "processor", "tokenizer"],
        "denoise": ["scheduler", "transformer"],
    }[stage]
    blocks = MiniMaxH3ImageBlocks()
    for name in list(blocks.sub_blocks):
        if name != stage:
            blocks.sub_blocks.pop(name)
    pipe = blocks.init_pipeline(str(directory))
    pipe.load_components(
        names=names,
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=str(directory),
        local_files_only=True,
    )
    if not all(getattr(pipe, key, None) is not None for key in names):
        raise ValueError("Cannot load the local H3 " + stage + " components")
    if device != "cpu":
        pipe.to(device)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    return pipe


def prompt_state(scene: Scene) -> Path:
    """Use one text embedding per caption even when several image sizes are requested."""
    digest = hashlib.sha256((scene.prompt + REVISIONS["h3"]).encode()).hexdigest()
    return ROOT / "h3" / "text" / (digest + ".safetensors")


@torch.inference_mode()
def prompts(scenes: list[Scene], device: str) -> None:
    """Evaluate the released Qwen3-VL text block once per unique prompt, without decoding."""
    pipe = h3_stage("text_encoder", device)
    for scene in scenes:
        filename = prompt_state(scene)
        if filename.exists():
            continue
        started = time.monotonic()
        state = pipe(prompt=scene.prompt)
        values = {
            name: state.get(name).cpu().contiguous()
            for name in ("prompt_embeds", "text_token_tags")
        }
        if values["prompt_embeds"].shape != (1, len(values["text_token_tags"]), 5120):
            raise ValueError("Unexpected H3 prompt representation")
        if not torch.isfinite(values["prompt_embeds"]).all():
            raise ValueError("Invalid prompt embedding")
        filename.parent.mkdir(parents=True, exist_ok=True)
        tmp = filename.with_suffix(".tmp")
        save_file(values, tmp, metadata={"prompt": scene.prompt, "revision": REVISIONS["h3"]})
        tmp.replace(filename)
        print(
            "conditioned",
            scene.name,
            values["prompt_embeds"].shape,
            round(time.monotonic() - started, 2),
            flush=True,
        )


@torch.inference_mode()
def minimax(scenes: list[Scene], device: str) -> None:
    """Run the native packed six-step schedule up to the final normalized spatial latent."""
    from safetensors.torch import load_file

    pipe = h3_stage("denoise", device)
    if len(pipe.config.sample_sigmas) != 7:
        raise ValueError("Expected six distilled steps")
    for scene in scenes:
        start = time.monotonic()
        condition = load_file(prompt_state(scene), device=device)
        codes = pipe(
            **condition,
            height=scene.height,
            width=scene.width,
            min_generation_area=1024,
            generator=torch.Generator(device="cpu").manual_seed(scene.seed),
            output="latents",
        )
        record("h3", scene, device, codes)
        print("seconds", round(time.monotonic() - start, 2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("flux", "h3"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=len(SUITE))
    parser.add_argument("--text-only", action="store_true", help="Run only the MiniMax text block")
    args = parser.parse_args()
    if args.source == "flux" and args.text_only:
        parser.error("Only MiniMax has a separate text cache")
    if not 0 <= args.start < args.stop <= len(SUITE):
        parser.error("Choose a non-empty interval of scenes")
    todo = [s for s in SUITE[args.start : args.stop] if not completed(args.source, s)]
    if todo:
        if args.source == "flux":
            klein(todo, args.device)
        else:
            if any(not prompt_state(scene).exists() for scene in todo):
                prompts(todo, args.device)
            if args.text_only:
                return
            minimax(todo, args.device)
    for scene in SUITE[args.start : args.stop]:
        assert completed(args.source, scene)


if __name__ == "__main__":
    main()
