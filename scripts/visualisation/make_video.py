#!/usr/bin/env python3
"""Assemble the slice_<step>.ppm images written by --is-slices into a video.

Usage:
  python3 scripts/visualisation/make_video.py <slice_folder> [--out slices.mp4] [--fps 10]

The images are sorted by time step (numerically: slice_50 comes before
slice_100), which a plain "ffmpeg -i slice_%d.ppm" cannot do because the
steps are not consecutive integers (0, 50, 100, ...). Requires ffmpeg.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="folder containing slice_<step>.ppm files")
    parser.add_argument("--out", default="slices.mp4", help="output video (default: slices.mp4)")
    parser.add_argument("--fps", type=int, default=10, help="frames per second (default: 10)")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found: install it or load it on this machine first")

    frames = sorted(
        (p for p in Path(args.folder).glob("slice_*.ppm") if re.fullmatch(r"slice_\d+\.ppm", p.name)),
        key=lambda p: int(re.search(r"\d+", p.stem).group()),
    )
    if not frames:
        sys.exit(f"no slice_<step>.ppm file in {args.folder}")

    # ffmpeg wants consecutive numbers: link the frames as 00000.ppm, 00001.ppm, ...
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            (Path(tmp) / f"{i:05d}.ppm").symlink_to(frame.resolve())
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-i", str(Path(tmp) / "%05d.ppm"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", args.out],
            check=True,
        )
    print(f"{len(frames)} frames (steps {frames[0].stem[6:]} to {frames[-1].stem[6:]}) -> {args.out}")


if __name__ == "__main__":
    main()