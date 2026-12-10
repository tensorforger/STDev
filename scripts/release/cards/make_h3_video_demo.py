"""Render the seven H3 video sample pairs with full-frame comparisons and a scale caption.

python scripts/release/cards/make_h3_video_demo.py ../comfyui_results_h3_video
"""

import argparse
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import style
from make_video import encode, probe

PANEL_WIDTH, PANEL_HEIGHT = 1440, 2040
DIVIDER, FOOTER_HEIGHT = 8, 120
SAMPLE_ORDER = ("A", "E", "F", "G", "B", "C", "D")


def make_footer(path: Path, source: tuple[int, int, str], result: tuple[int, int, str]) -> None:
    width, height, _ = source
    scale = Fraction(result[0], width)
    if scale not in (2, 4) or Fraction(result[1], height) != scale:
        raise ValueError(f"Unexpected upscale from {source} to {result}")
    right_title = "Steppe H3  ·  2× upscale" if scale == 2 else "Steppe H3  ·  Chained 4× upscale (2× → 2×)"
    total_width = PANEL_WIDTH * 2 + DIVIDER
    footer = style.Layer(total_width, FOOTER_HEIGHT)
    footer.rectangle((0, 0, total_width, FOOTER_HEIGHT), fill=style.BACKGROUND)
    for offset, title, stream, color in (
        (0, "Original H3 video", source, style.TEXT),
        (PANEL_WIDTH + DIVIDER, right_title, result, style.ACCENT),
    ):
        width, height, rate = stream
        footer.text((offset + 34, 39), title, style.DISPLAY_MEDIUM, 38, color, anchor="lm")
        footer.text((offset + 34, 87), f"{width} × {height}  ·  {Fraction(rate)} fps",
                    style.MONO, 26, style.TEXT_DIM, anchor="lm")
    footer.flatten().convert("RGB").save(path)


def render_pair(directory: Path, sample: str, temporary: Path) -> Path:
    low, high = (directory / f"{sample}_{suffix}.mp4" for suffix in ("lr", "hr"))
    source, result = probe(low), probe(high)
    if source[0] * PANEL_HEIGHT != PANEL_WIDTH * source[1] or Fraction(result[2]) != 32:
        raise ValueError(f"Unexpected H3 sample geometry or rate for {sample}: {source}, {result}")
    footer = temporary / f"{sample}.png"
    make_footer(footer, source, result)
    segment = temporary / f"{sample}.mp4"
    width, height = PANEL_WIDTH, PANEL_HEIGHT
    graph = (
        f"[0:v]fps={result[2]},scale={width}:{height}:flags=bicubic,setsar=1,"
        f"pad={width + DIVIDER}:{height}:0:0:color=0x0b0c0e[left];"
        f"[1:v]scale={width}:{height}:flags=lanczos,setsar=1[right];"
        f"[left][right]hstack=shortest=1,pad=iw:ih+{FOOTER_HEIGHT}:0:0[panels];"
        f"[2:v]scale=iw:ih:out_color_matrix=bt709,format=yuv420p[caption];"
        f"[panels][caption]overlay=0:{height}[out]"
    )
    encode([
        "-i", str(low), "-i", str(high), "-i", str(footer), "-filter_complex_threads", "4",
        "-filter_complex", graph, "-map", "[out]", "-an", "-map_metadata", "-1",
        "-c:v", "libx264", "-threads", "12", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", str(segment),
    ])
    return segment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input_directory / "steppe_h3_video_comparison.mp4"
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        temporary = Path(work)
        playlist = temporary / "segments.ffconcat"
        with playlist.open("w") as file:
            for sample in SAMPLE_ORDER:
                segment = render_pair(args.input_directory, sample, temporary)
                duration = subprocess.check_output([
                    "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=duration", "-of", "csv=p=0", str(segment),
                ], text=True).strip()
                file.write(f"file '{segment.name}'\nduration {duration}\n")
                print(f"{sample}  {duration} s", flush=True)
        staged = temporary / "demo.mp4"
        encode(["-f", "concat", "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(staged)])
        staged.replace(output)
    print(output)


if __name__ == "__main__":
    main()
