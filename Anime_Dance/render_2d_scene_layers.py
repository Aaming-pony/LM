"""Render revised 2D dance and matching background and transparent character tracks."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from render_2d_cels import extract_cells
from render_2d_full_dance import FPS, LAST_FRAME, STARTS, root_travel

SIZE = (1280, 720)
FLOOR = 655
MODEL_HEIGHT = 530
SOURCE_HEIGHT = 200
SCENE_STARTS = (0, 6, 12, 18)


def head_top(image, center):
    mask = np.asarray(image.getchannel("A"))
    radius = max(4, round(image.height * 0.056))
    x = round(center)
    strip = mask[:round(image.height * 0.32), max(0, x-radius):x+radius]
    y = np.flatnonzero(np.sum(strip > 170, axis=1) >= radius // 2 + 1)
    return int(y[0]) if y.size else 0


def clean_matte(image, center):
    alpha = image.getchannel("A")
    mask = alpha.point(lambda value: 255 if value >= 130 else 0)
    padded = ImageOps.expand(mask, border=1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)
    labels = np.asarray(padded)[1:-1, 1:-1]
    matte = np.array(alpha)
    y, x = np.ogrid[:image.height, :image.width]
    # Closed holes in the face should be opaque even if the skin is close to the pink key.
    face = (abs(x-center) < image.height*.14) & (y < head_top(image, center)+image.height*.21)
    matte[(labels == 0) & face] = 255
    result = image.copy()
    result.putalpha(Image.fromarray(matte).filter(ImageFilter.MinFilter(3)))
    return result


def opening(art):
    keys = extract_cells(art / "opening-glasses-keys.png")
    extras = extract_cells(art / "opening-glasses-inbetweens.png")
    for index, (key, extra) in enumerate(zip(keys, extras, strict=True)):
        if index == 5:
            image, center = extra
            extra = (image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), image.width - 1 - center)
        yield key, 2
        yield extra, 3


def cel_groups(art):
    yield list(opening(art))
    for start, end in zip(STARTS, (*[s * FPS for s in STARTS[1:]], LAST_FRAME), strict=True):
        cels = list(extract_cells(art / f"2d-cels-{start:02}.png", rows=4))
        duration = end - start * FPS
        yield [(cel, round((i + 1) * duration / len(cels)) - round(i * duration / len(cels)))
               for i, cel in enumerate(cels)]


def character_layer(cel, center, measured_height, travel):
    cel = clean_matte(cel, center)
    # Establish a shared drawing density before upscaling, avoiding a sharper first section.
    sample = SOURCE_HEIGHT / measured_height
    standardized = cel.resize(tuple(round(n * sample) for n in cel.size), Image.Resampling.LANCZOS)
    display = MODEL_HEIGHT / SOURCE_HEIGHT
    scaled = standardized.resize(tuple(round(n * display) for n in standardized.size),
                                   Image.Resampling.LANCZOS)
    layer = Image.new("RGBA", SIZE)
    ImageDraw.Draw(layer).ellipse((550+travel, FLOOR-9, 730+travel, FLOOR+12),
                                  fill=(53, 38, 55, 61))
    layer = layer.filter(ImageFilter.GaussianBlur(8))
    left = round(SIZE[0]/2 + travel - center * sample * display)
    layer.alpha_composite(scaled, (left, FLOOR - scaled.height))
    return layer


def backgrounds(path):
    with Image.open(path) as atlas:
        w, h = atlas.size
        for y in range(2):
            for x in range(2):
                plate = atlas.crop((x*w//2, y*h//2, (x+1)*w//2, (y+1)*h//2))
                yield ImageOps.fit(plate.convert("RGB"), SIZE, Image.Resampling.LANCZOS)


def encoder(output, mode, audio):
    alpha = mode == "character"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format",
           "rgba" if alpha else "rgb24", "-video_size", "1280x720", "-framerate", str(FPS),
           "-i", "pipe:0"]
    if mode == "composite":
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"]
    cmd += ["-t", str(LAST_FRAME/FPS), "-vf", "fps=60,scale=1920:1080:flags=lanczos"]
    if alpha:
        cmd += ["-c:v", "qtrle", "-pix_fmt", "argb"]
    else:
        cmd += ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    return subprocess.Popen([*cmd, str(output)], stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("art", "poses", "audio", "atlas", "output_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plates = list(backgrounds(args.atlas))
    travel = root_travel(args.poses)
    outputs = {
        "composite": args.output_dir / "dance-2d-multiscene-60fps.mp4",
        "background": args.output_dir / "dance-background-layer-60fps.mp4",
        "character": args.output_dir / "dance-character-layer-60fps.mov",
    }
    temps = {name: path.with_stem(path.stem + ".tmp") for name, path in outputs.items()}
    written = 0
    with ExitStack() as stack:
        pipes = {name: stack.enter_context(encoder(path, name, args.audio))
                 for name, path in temps.items()}
        for group, cels in enumerate(cel_groups(args.art)):
            heights = [cel.height-head_top(cel, center) for (cel, center), _ in cels]
            typical = median(heights)
            print(f"Section {group+1}: calibrated source height {typical:g}", flush=True)
            for (cel, center), hold in cels:
                shift = 0 if group == 0 else travel[written]
                layer = character_layer(cel, center, typical, shift)
                offset = max(i for i, start in enumerate(SCENE_STARTS) if start*FPS <= written)
                plate = plates[offset]
                composite = plate.copy()
                composite.paste(layer, (0, 0), layer)
                data = {"composite": composite.tobytes(), "background": plate.tobytes(),
                        "character": layer.tobytes()}
                for _ in range(hold):
                    for key, pixels in data.items():
                        pipes[key].stdin.write(pixels)
                written += hold
        for process in pipes.values():
            process.stdin.close()
        if any(process.wait() for process in pipes.values()) or written != LAST_FRAME:
            raise SystemExit("Export failed or wrong frame count")
    for name, temp in temps.items():
        temp.replace(outputs[name])


if __name__ == "__main__":
    main()
