"""Queue MiniMax-H3-Image generations in a running ComfyUI (API) and save the raw latents."""

import json
import urllib.request

SERVER = "http://127.0.0.1:8189"
WORKFLOW_PATH = "/home/user/comfyui/user/default/workflows/h3_image_to_flux_2_steppe_image_translate.json"
SHORT_PROMPT = "A photo of a red vintage car parked on a cobblestone street in an old european town, sunny afternoon, people walking by, shop signs."


def user_prompt() -> str:
    workflow = json.load(open(WORKFLOW_PATH))
    return next(node for node in workflow["nodes"] if node["id"] == 13)["widgets_values"][0]


def build_prompt(text: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return {
        "unet": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"},
        },
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "type": "minimax",
                "device": "default",
            },
        },
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
        "cond": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": text, "width": width, "height": height},
        },
        "zero": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["cond", 0]}},
        "guider": {
            "class_type": "CFGGuider",
            "inputs": {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["zero", 0], "cfg": 1.0},
        },
        "sched": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["unet", 0], "scheduler": "simple", "steps": 6, "denoise": 1.0},
        },
        "sampler": {"class_type": "SamplerLCM", "inputs": {"s_noise": 1.0, "s_noise_end": 0.9, "noise_clip_std": 0.0}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "sample": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["noise", 0],
                "guider": ["guider", 0],
                "sampler": ["sampler", 0],
                "sigmas": ["sched", 0],
                "latent_image": ["cond", 1],
            },
        },
        "save": {"class_type": "SaveLatent", "inputs": {"samples": ["sample", 0], "filename_prefix": prefix}},
    }


def queue(prompt: dict) -> None:
    request = urllib.request.Request(
        f"{SERVER}/prompt", data=json.dumps({"prompt": prompt}).encode(), headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(request).read()


def main() -> None:
    long_prompt = user_prompt()
    sizes = [(1024, 1024), (2048, 2048), (1184, 1760), (1664, 2496)]
    seeds = [11, 22, 33, 44, 55, 66]
    jobs = []
    for width, height in sizes:
        for seed in seeds:
            jobs.append(("long", long_prompt, width, height, seed))
    for width, height in [(2048, 2048), (1664, 2496)]:
        for seed in seeds[:3]:
            jobs.append(("short", SHORT_PROMPT, width, height, seed))
    for name, text, width, height, seed in jobs:
        queue(build_prompt(text, width, height, seed, f"h3_glitch/{name}_{width}x{height}_s{seed}"))
    print(len(jobs), "queued")


if __name__ == "__main__":
    main()
