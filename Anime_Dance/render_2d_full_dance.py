"""Assemble all ten dance sections as 2D exposures without interpolated frames."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

from PIL import Image, ImageOps

from render_2d_cels import compose, extract_cells

FPS = 30
LAST_FRAME = 618
STARTS = tuple(range(2, 20, 2))


def opening(directory, background=None):
    keys = extract_cells(directory / "opening-glasses-keys.png")
    extras = extract_cells(directory / "opening-glasses-inbetweens.png")
    for index, (key, extra) in enumerate(zip(keys, extras, strict=True)):
        if index == 5:
            image, center = extra
            extra = (image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), image.width - 1 - center)
        yield compose(*key, background=background), 2
        yield compose(*extra, background=background), 3


def section(directory, start, end_frame, travel, background=None):
    sheet = directory / f"2d-cels-{start:02}.png"
    rows = 4
    artwork = list(extract_cells(sheet, rows=rows))
    heights = [image.height for image, _ in artwork]
    typical_height = median(heights)
    if min(heights) < 0.58 * typical_height:
        raise ValueError(f"Clipped or empty figure in {sheet}")
    scale = 552 / typical_height
    first_frame = start * FPS
    duration = end_frame - first_frame
    for i, (image, center) in enumerate(artwork):
        hold = round((i + 1) * duration / len(artwork)) - round(i * duration / len(artwork))
        source_frame = first_frame + round(i * duration / len(artwork))
        yield compose(image, center, scale, travel[source_frame], background), hold


def root_travel(path):
    frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
    hip_x = [(f["pixels_normalized"][23][0] + f["pixels_normalized"][24][0]) / 2
             for f in frames]
    filtered = [median(hip_x[max(0, i - 3):i + 4]) for i in range(len(hip_x))]
    origin = filtered[60]
    return [round(max(-130, min(130, (x - origin) * 650))) for x in filtered]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("art", "poses", "audio", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--fps", type=int, choices=(30, 60), default=30)
    args = parser.parse_args()
    background = None
    if args.background:
        with Image.open(args.background) as source:
            background = ImageOps.fit(source.convert("RGB"), (1280, 720),
                                      method=Image.Resampling.LANCZOS)
    filters = "scale=1920:1080:flags=lanczos"
    if args.fps != FPS:
        filters = f"fps={args.fps}," + filters
    travel = root_travel(args.poses)
    temp = args.output.with_name(args.output.stem + ".tmp.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x720", "-framerate", str(FPS), "-i", "pipe:0",
               "-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0",
               "-t", str(LAST_FRAME / FPS), "-vf", filters,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-movflags", "+faststart", str(temp)]

    def write(sequence, encoder):
        total = 0
        for cel, hold in sequence:
            pixels = cel.tobytes()
            for _ in range(hold):
                encoder.stdin.write(pixels)
            total += hold
        return total

    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        written = write(opening(args.art, background), encoder)
        for start, next_start in zip(STARTS, (*STARTS[1:], None), strict=True):
            end = LAST_FRAME if next_start is None else next_start * FPS
            written += write(section(args.art, start, end, travel, background), encoder)
            print(f"Completed {start}–{end / FPS:g}s ({written} frames)", flush=True)
        encoder.stdin.close()
        if encoder.wait() or written != LAST_FRAME:
            raise SystemExit("Dance export failed or wrong frame count")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
