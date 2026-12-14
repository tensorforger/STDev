"""Preserve a matched subset of sampled codes and frequency summaries for quality analysis."""

import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
import frequency

EXAMPLES = (350, 841)


class Observation:
    """Copy material from each finished prediction without changing any benchmark tensor."""

    def __init__(self, count: int) -> None:
        self.count = count
        rows = ((np.arange(128) + 0.5) * 1000 / 128).astype(int).tolist()
        self.selected = sorted(i for i in set(rows + list(range(32)) + list(EXAMPLES)) if i < count)
        self.names: list[int] = []
        self.codes: list[torch.Tensor] = []
        self.photos: dict[int, torch.Tensor] = {}
        self.tasks: list[Future[torch.Tensor]] = []
        self.pool = ThreadPoolExecutor(max_workers=1)

    def latents(self, indices: torch.Tensor, sampled: torch.Tensor) -> None:
        """Save raw Steppe predictions [B,32,128,128] at selected CPU row indices [B]."""
        rows = [i for i, n in enumerate(indices.tolist()) if n in self.selected]
        if rows:
            self.names.extend(indices[rows].tolist())
            self.codes.append(sampled[rows].detach().float().cpu())

    def pixels(
        self, indices: torch.Tensor, predicted: torch.Tensor, original: torch.Tensor
    ) -> None:
        """Observe two quantized RGB [B,3,1024,1024] tensors in [0,1] with CPU row indices [B]."""
        if len(self.tasks) >= 2:
            self.tasks[-2].result()
        rgb = predicted.detach().cpu()
        for i, n in enumerate(indices.tolist()):
            if n in EXAMPLES:
                self.photos[n] = rgb[i].clone()
        self.tasks.append(self.pool.submit(frequency.statistics, rgb, original.detach().cpu()))

    def finish(self, folder: Path) -> None:
        """Store thumbnails in the full native resolution and the corresponding analysis arrays."""
        self.pool.shutdown(wait=True)
        moments = [task.result() for task in self.tasks]
        assert sum(len(t) for t in moments) == self.count
        assert self.selected == self.names
        values = torch.cat(self.codes)
        assert values.shape == (len(self.names), 32, 128, 128) and values.isfinite().all()
        folder.mkdir(parents=True, exist_ok=True)
        frequency.save(folder / "frequency.npy", moments)
        temporary = folder / "predictions.tmp"
        torch.save(dict(indices=self.names, predicted=values), temporary)
        temporary.replace(folder / "predictions.pt")
        for index, pixels in self.photos.items():
            array = pixels.movedim(0, -1).mul(255).round().byte().numpy()
            Image.fromarray(array).save(folder / "images" / f"{index:04d}.png")
