"""Check whether decoder-dependent Inception changes also affect CLIP zero-shot recognition."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from analyze import standard_error
from clip_eval import CLIP, PROMPTS, distance, feature_file, input_data
from common import write_json
from frozen_curve import payload, read
from response_controls import BASE, ROOT, START, TRIALS, digest
from response_swap import combine, samples, shelf

OUTPUT = ROOT / "semantic"
SWAPS = ("teacher_detail", "teacher_coarse", "match_power")
NAMES = (BASE, START, *SWAPS, *TRIALS)


def inputs(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover [3925,128,128,3] RGB bytes and [3925] class labels for the exact FID inputs."""
    if name not in SWAPS:
        image, labels, _ = samples(name)
        return image, labels
    ref, labels, _ = samples(BASE)
    student, order, _ = samples(START)
    assert torch.equal(order, labels)
    record = read(shelf("cuda") / START / name / "metrics.json")
    images = torch.cat(
        [
            combine(x, y, name, record["stats"], record["top_boost"])
            for x, y in zip(ref.split(64), student.split(64), strict=True)
        ]
    )
    assert payload(images) == record["sha256"]
    return images, labels


def reference() -> dict:
    return torch.load(feature_file("real"), map_location="cpu", weights_only=True)


@torch.inference_mode()
def extract(names: list[str], batch: int, smoke: bool) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True, dtype=torch.float32).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    preprocess = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    text = tokenizer(list(PROMPTS), padding=True, return_tensors="pt")
    prompts = functional.normalize(
        model.text_projection(model.text_model(**text).pooler_output), dim=1
    )
    model.cuda()
    weights = digest(CLIP / "model.safetensors")
    ref = reference()
    assert ref["weights_sha256"] == weights and ref["prompts"] == PROMPTS
    assert ref["features"].shape == (3925, 768) and prompts.shape == (10, 768)

    def project(x: torch.Tensor) -> torch.Tensor:
        """Transform CPU RGB bytes [B,128,128,3] to raw CPU image embeddings [B,768]."""
        data = preprocess(images=x.permute(0, 3, 1, 2), return_tensors="pt").pixel_values
        assert data.shape == (len(x), 3, 224, 224)
        hidden = model.vision_model(pixel_values=data.cuda()).pooler_output
        return model.visual_projection(hidden).cpu()

    real, classes = input_data("real")
    per_class = 4
    indices = torch.cat([torch.where(classes == i)[0][:per_class] for i in range(10)])
    replay = project(torch.from_numpy(real[indices.numpy()]))
    baseline = ref["features"][indices]
    agreement = functional.cosine_similarity(baseline, replay)
    difference = (baseline - replay).norm(dim=1) / baseline.norm(dim=1)
    print(
        "CPU reference check",
        len(agreement),
        float(agreement.min()),
        float(difference.max()),
        flush=True,
    )
    assert torch.equal(ref["labels"], classes)
    assert hashlib.sha256(real.tobytes()).hexdigest() == ref["samples_sha256"]
    assert float(agreement.min()) > 0.9999 and float(difference.max()) < 0.005
    if smoke:
        return
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name in names:
        start = time.monotonic()
        rgb, labels = inputs(name)
        embedding = torch.cat([project(x) for x in rgb.split(batch)])
        assert torch.isfinite(embedding).all() and embedding.shape == ref["features"].shape
        scores = functional.normalize(embedding, dim=1) @ prompts.T
        record = dict(
            features=embedding,
            scores=scores,
            labels=labels,
            rgb=payload(rgb),
            weights=weights,
            prompts=PROMPTS,
            max_relative_error=float(difference.max()),
            seconds=time.monotonic() - start,
        )
        torch.save(record, OUTPUT / (name + ".pt"))
        print(
            name,
            float((scores.argmax(1) == labels).float().mean()),
            round(record["seconds"], 1),
            flush=True,
        )


def report() -> None:
    control = reference()
    real = control["features"]
    summaries = {}
    for name in NAMES:
        item = torch.load(OUTPUT / (name + ".pt"), map_location="cpu", weights_only=True)
        assert (
            item["weights"] == control["weights_sha256"] and item["prompts"] == control["prompts"]
        )
        image, labels = inputs(name)
        assert payload(image) == item["rgb"] and torch.equal(labels, item["labels"])
        predicted = item["scores"].argmax(1)
        hits = (predicted == labels).double()
        matched = item["scores"].gather(1, labels[:, None]).flatten().double()
        features = item["features"]
        if name == BASE:
            teacher = hits, matched, features, predicted
        elif name == START:
            student = hits, matched
        record = dict(
            accuracy=float(hits.mean()),
            cosine=float(matched.mean()),
            clip_fd=distance(real, features),
            normalized_clip_fd=distance(
                functional.normalize(real, dim=1), functional.normalize(features, dim=1)
            ),
            image_cosine=float(functional.cosine_similarity(features, teacher[2]).mean()),
            changes=float((teacher[3] != predicted).double().mean()),
            max_relative_error=item["max_relative_error"],
        )
        for label, reference_values in (
            ("vs_original", teacher),
            ("vs_start", student if name != BASE else teacher),
        ):
            if name == BASE and label == "vs_start":
                continue
            delta = hits - reference_values[0]
            cos = matched - reference_values[1]
            record[label] = dict(
                accuracy=float(delta.mean()),
                accuracy_se=standard_error(delta, labels),
                cosine=float(cos.mean()),
                cosine_se=standard_error(cos, labels),
            )
        print(
            name,
            *(
                round(record[k], 5)
                for k in ("accuracy", "clip_fd", "cosine", "image_cosine", "changes")
            ),
            round(record["vs_original"]["accuracy_se"], 5),
            flush=True,
        )
        summaries[name] = record
    write_json(OUTPUT / "summary.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    assert all(n in NAMES for n in args.names)
    if args.report:
        report()
    else:
        extract(args.names or NAMES, args.batch, args.smoke)
