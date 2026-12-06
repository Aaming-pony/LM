"""Render a local 30 fps pose-review video against the original frame sequence."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw


LINKS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 31), (28, 32),
)
WIDTH, HEIGHT = 540, 960


def draw_frame(frame, directory):
    with Image.open(directory / f"frame_{frame['frame']:04d}.png") as source:
        image = source.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    points = frame["pixels_normalized"]
    if points:
        for a, b in LINKS:
            endpoints = [(int(points[i][0] * WIDTH), int(points[i][1] * HEIGHT)) for i in (a, b)]
            reliable = min(points[i][3] for i in (a, b)) >= 0.65
            color = "#4cf4d5" if reliable else "#ffc372"
            draw.line(endpoints, fill="#191a25", width=7)
            draw.line(endpoints, fill=color, width=4)
            for x, y in endpoints:
                draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline="#191a25")
    label = f"F{frame['frame']:04d} | {frame['seconds']:.3f}s"
    if not points:
        label += " | no detection"
    draw.rectangle((12, HEIGHT-46, 230, HEIGHT-14), fill="#191a25")
    draw.text((20, HEIGHT-39), label, fill="white")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = json.loads(args.poses.read_text(encoding="utf-8"))["frames"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.stem + ".tmp.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "30", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(draw_frame(frame, args.frames).tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise SystemExit("FFmpeg failed to encode review video")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
