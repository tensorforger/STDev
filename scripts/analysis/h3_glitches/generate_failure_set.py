"""Queue diverse 2-4 MP (and 1024 control) H3-Image generations that save raw latents (failure set for weight editing)."""

import itertools
import json
import urllib.request

from generate_h3_latents import SERVER, build_prompt, user_prompt

PROMPTS = {
    "portrait_man": "Close-up outdoor portrait of a middle aged man with light stubble, soft overcast daylight, plain beige stucco wall behind him, natural skin texture, shot on a 50mm lens, realistic photo.",
    "beauty": "Beauty close-up photo of a young woman with freckles and bare shoulders, soft window light, pale grey background, natural skin, editorial magazine photo.",
    "interior": "A minimalist living room with white plaster walls, a light grey sofa, a wooden coffee table and a large window, soft afternoon light, real estate photography.",
    "street": "Street photo of an elderly woman with grey hair in a dark wool coat walking past a pastel blue building, evening light, candid documentary photo.",
}
SIZES = [(1664, 2496), (2048, 2048), (2368, 1760)]
SEEDS = [101, 202, 303]


def main() -> None:
    prompts = dict(PROMPTS, fashion=user_prompt())
    count = 0
    for (name, text), (width, height), seed in itertools.product(prompts.items(), SIZES, SEEDS):
        if (width, height) != SIZES[SEEDS.index(seed) % len(SIZES)]:
            continue
        payload = build_prompt(text, width, height, seed, f"h3_failure/{name}_{width}x{height}_s{seed}")
        urllib.request.urlopen(
            urllib.request.Request(
                f"{SERVER}/prompt",
                data=json.dumps({"prompt": payload}).encode(),
                headers={"Content-Type": "application/json"},
            )
        ).read()
        count += 1
    for name, text in prompts.items():
        payload = build_prompt(text, 1024, 1024, 404, f"h3_failure/{name}_1024x1024_s404")
        urllib.request.urlopen(
            urllib.request.Request(
                f"{SERVER}/prompt",
                data=json.dumps({"prompt": payload}).encode(),
                headers={"Content-Type": "application/json"},
            )
        ).read()
        count += 1
    print(count, "queued")


if __name__ == "__main__":
    main()
