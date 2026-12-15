"""Equal-update RGB flow training on the common Imagenette token grid."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY
from stdev.training.ema import ModelEMA

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from dit import WIDTH, DiT, positional_embedding
from imagenette_linear_probe import CACHE, VAES, common_grid, load_split

OUTPUT = BENCHMARK_OUTPUTS_DIRECTORY / "imagenette2_320_vae_dit_256"
SHARED = {
    "steppe_wit": "steppe_teacher",
    "steppe_preview": "steppe_teacher",
    "qwen_image_2_1_texture_fix": "qwen_image_2_1",
}
BATCH = 64
SEED = 910
MAX_CHANNELS = 128
UPDATES = 30720
GROUP = 16
EMA = 0.999


def write_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def make_model(channels: int) -> DiT:
    """Construct the same reference model before changing width-dependent projections."""
    torch.manual_seed(SEED)
    model = DiT()
    model.position = positional_embedding(16)
    if channels != MAX_CHANNELS:
        model.patch = nn.Linear(channels, WIDTH)
        model.output = nn.Linear(WIDTH, channels)
        nn.init.xavier_uniform_(model.patch.weight)
        nn.init.zeros_(model.patch.bias)
        nn.init.zeros_(model.output.weight)
        nn.init.zeros_(model.output.bias)
    return model.cuda()


def digest(model: nn.Module, shared_only: bool) -> str:
    result = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if shared_only and name.startswith(("patch.", "output.")):
            continue
        result.update(name.encode())
        result.update(tensor.cpu().numpy().tobytes())
    return result.hexdigest()


def tokens(latents: torch.Tensor) -> torch.Tensor:
    """Native FP32 [N,C,H,W] to [N,256,D] on the lossless common grid."""
    return common_grid(latents).flatten(2).transpose(1, 2).contiguous()


class Training:
    """A fixed-shape CUDA graph with a width-independent stream of training draws."""

    def __init__(self, examples: torch.Tensor, labels: torch.Tensor) -> None:
        """Standardized CUDA bf16 [N,256,D] examples and CUDA int64 labels [N] in 0..9."""
        self.examples = examples
        self.labels = labels
        self.model = make_model(examples.shape[-1])
        self.initial = digest(self.model, False)
        self.shared = digest(self.model, True)
        self.ema = ModelEMA(self.model, decay=EMA, warmup_updates=0)
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
            capturable=True,
        )
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.manual_seed(SEED + 1)
        for _ in range(5):
            self.step()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.metrics = self.step()
        self.graph.replay()
        first = self.metrics.clone()
        self.graph.replay()
        assert not torch.equal(first[2:], self.metrics[2:])
        for state in self.optimizer.state.values():
            for tensor in state.values():
                tensor.zero_()
        assert digest(self.model, False) == self.initial == digest(self.ema.ema_model, False)

    def step(self) -> torch.Tensor:
        """One AdamW and EMA step to [loss, gradient norm, batch and noise fingerprints]."""
        self.optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(self.examples), (BATCH,), device="cuda")
        clean = self.examples.index_select(0, index).float()
        labels = self.labels.index_select(0, index)
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        noise = torch.randn(BATCH, 256, MAX_CHANNELS, device="cuda")[:, :, : clean.shape[-1]]
        state = clean.lerp(noise, sigma[:, None, None])
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, labels)
        loss = (velocity - (noise - clean)).square().mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.ema.ema_params, self.ema.model_params, 1 - EMA)
        return torch.stack(
            (
                loss.detach(),
                norm,
                index[0].float(),
                index[-1].float(),
                sigma[0],
                sigma[-1],
                noise[0, 0, 0],
                noise[-1, -1, 15],
            )
        )

    def train(self, updates: int, directory: Path) -> dict:
        assert updates % GROUP == 0
        torch.cuda.synchronize()
        start = time.monotonic()
        curve = []
        draws = hashlib.sha256()
        for end in range(GROUP, updates + 1, GROUP):
            warmup = min(1.0, end / min(1000, updates // 4))
            decay = min(1.0, 0.1 + 2.7 * (1 - end / updates))
            self.rate.fill_(0.0003 * warmup * decay)
            for _ in range(GROUP):
                self.graph.replay()
            metrics = self.metrics.cpu()
            loss, norm = metrics[:2].tolist()
            if not math.isfinite(loss + norm):
                raise FloatingPointError((end, loss, norm))
            draws.update(metrics[2:].numpy().tobytes())
            if end % 512 == 0 or end in (GROUP, updates):
                elapsed = time.monotonic() - start
                curve.append(dict(step=end, loss=loss, norm=norm, seconds=elapsed))
                print(directory.name, curve[-1], flush=True)
                if (directory / "control" / "stop").exists():
                    raise SystemExit("Stopped by control file")
        assert all(int(state["step"]) == updates for state in self.optimizer.state.values())
        return dict(
            updates=updates,
            batch=BATCH,
            channels=self.examples.shape[-1],
            seed=SEED,
            ema=EMA,
            parameters=sum(p.numel() for p in self.model.parameters()),
            initial=self.initial,
            shared=self.shared,
            draws=draws.hexdigest(),
            seconds=elapsed,
            curve=curve,
        )


def train_one(name: str, directory: Path, updates: int, manifest: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "control").mkdir(exist_ok=True)
    train = tokens(load_split(name, "train", manifest))
    scale, center = torch.std_mean(train, dim=(0, 1), correction=0)
    assert scale.min() > 1e-6
    labels = torch.tensor(manifest["splits"]["train"]["labels"], device="cuda")
    trainer = Training(((train - center) / scale).bfloat16(), labels)
    record = trainer.train(updates, directory)
    record["encoder"] = name
    save_file(
        dict(center=center, scale=scale, **trainer.ema.state_dict()), directory / "ema.safetensors"
    )
    write_json(directory / "train.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((CACHE / "manifest.json").read_text())
    root = DEV_DIRECTORY / "imagenette_dit_smoke" if args.smoke else OUTPUT
    names = (
        ["steppe_teacher", "flux_1", "sdxl", "minimax_h3_image"]
        if args.smoke
        else [n for n in VAES if n not in SHARED]
    )
    signatures = {}
    for name in names:
        directory = root / name
        if not args.smoke and (directory / "train.json").exists():
            record = json.loads((directory / "train.json").read_text())
            assert record["updates"] == UPDATES and (directory / "ema.safetensors").exists()
        else:
            with torch.cuda.stream(torch.cuda.Stream()):
                record = train_one(name, directory, 160 if args.smoke else UPDATES, manifest)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        for key, value in (
            ("draws", record["draws"]),
            ("shared", record["shared"]),
            (record["channels"], record["initial"]),
        ):
            assert signatures.setdefault(key, value) == value, (key, name)
        print(
            name,
            record["channels"],
            record["seconds"],
            record["draws"],
            record["shared"],
            flush=True,
        )


if __name__ == "__main__":
    main()
