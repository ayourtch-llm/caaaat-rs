"""Tiny PNG frames + audio → mp4 mux helper.

Uses imageio-ffmpeg's bundled ffmpeg binary (no system ffmpeg required).

Usage:
    python tmp/mux_video.py <frames_dir> <wav_path> <out.mp4> [--fps 24]
"""

import argparse
import glob
import os
import subprocess
import sys

import imageio_ffmpeg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", help="dir with frame_b0_NNNNNN.png files")
    ap.add_argument("wav", help="audio file to mux")
    ap.add_argument("out", help="output mp4 path")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--prefix", default="frame_b0_")
    args = ap.parse_args()

    frames = sorted(glob.glob(os.path.join(args.frames_dir, f"{args.prefix}*.png")))
    if not frames:
        sys.exit(f"no frames found in {args.frames_dir} (prefix={args.prefix})")
    print(f"found {len(frames)} frames")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    pattern = os.path.join(args.frames_dir, f"{args.prefix}%06d.png")

    cmd = [
        ffmpeg, "-y",
        "-framerate", str(args.fps),
        "-i", pattern,
        "-i", args.wav,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        args.out,
    ]
    print("running:", " ".join(cmd))
    r = subprocess.run(cmd, check=False)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
