import base64
import re
from pathlib import Path

import numpy as np
import torch
from torch.profiler._memory_profiler import MemoryProfileTimeline

BYTES_PER_MEGABYTE = 1024**2
PROFILE_TABLE_ROW_LIMIT = 20


def _extract_memory_statistics(
    profiler: torch.profiler.profile,
) -> tuple[float, float]:
    """
    returns:
        peak and time-weighted average of allocated CUDA memory during the profiled pass, in MB
    """
    times, sizes = MemoryProfileTimeline(profiler._memory_profile())._coalesce_timeline("cuda:0")
    times = np.array(times, dtype=np.float64)  # [N]
    total_bytes = np.array(sizes, dtype=np.float64).sum(axis=1)  # [N]
    durations = np.diff(times)  # [N - 1]
    if durations.sum() > 0:
        average_bytes = float((total_bytes[:-1] * durations).sum() / durations.sum())
    else:
        average_bytes = float(total_bytes.mean())
    return float(total_bytes.max()) / BYTES_PER_MEGABYTE, average_bytes / BYTES_PER_MEGABYTE


def _save_memory_timeline_image(profiler: torch.profiler.profile, image_path: Path) -> None:
    html_path = image_path.with_suffix(".html")
    profiler.export_memory_timeline(str(html_path), device="cuda:0")
    html = html_path.read_text(encoding="utf-8")
    match = re.search(r'<img[^>]+src=["\']data:image/png;base64,([^"\']+)["\']', html)
    image_path.write_bytes(base64.b64decode(match.group(1)))
    html_path.unlink()


def _save_time_profile_artifacts(profiler: torch.profiler.profile, profile_directory: Path) -> None:
    profile_directory.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(profile_directory / "trace.json"))
    for sort_key in ("self_cpu_time_total", "self_cuda_time_total"):
        table = profiler.key_averages().table(sort_by=sort_key, row_limit=PROFILE_TABLE_ROW_LIMIT)
        (profile_directory / f"table_{sort_key}.txt").write_text(table)


