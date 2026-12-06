"""Assemble a hand-drawn cel sheet into a timed 2D dance preview."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def extract_cells(path, rows=2, columns=6):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    palette = np.median(rgb[6:16, :, :], axis=(0, 1))
    cell_width = width / columns
    for row in range(rows):
        row_rgb = rgb[row*height//rows:(row+1)*height//rows]
        # Use the background gap between drawings when a wide arm crosses the
        # nominal grid line. Include skin-tone pixels in the silhouette score.
        deviation = np.linalg.norm(row_rgb.astype(np.float32)-palette,axis=2)
        colored = row_rgb.min(axis=2) < 213
        ink = ((deviation > 36) & colored).sum(axis=0)
        near_ink = np.convolve(ink, np.ones(9,dtype=int),mode='same')
        boundaries = [0]
        for c in range(1,columns):
            nominal = c*width//columns
            radius = round(cell_width*.27)
            candidates = np.arange(nominal-radius,nominal+radius+1)
            # Prefer the original boundary whenever it has clear space.
            score = near_ink[candidates] + np.abs(candidates-nominal)*.025
            boundaries.append(int(candidates[np.argmin(score)]))
        boundaries.append(width)
        for column in range(columns):
            tile = row_rgb[:,boundaries[column]:boundaries[column+1]]
            distance = np.linalg.norm(tile.astype(np.float32)-palette, axis=2)
            matte = (np.clip((distance-16)/35, 0, 1) * 255).astype(np.uint8)
            # Ignore pale grid rules at the cell borders, including anti-aliased edges.
            edge = np.ones(matte.shape, dtype=bool)
            edge[8:-8, 8:-8] = False
            matte[edge & (tile.min(axis=2) > 210)] = 0
            image = Image.fromarray(tile).convert("RGBA")
            image.putalpha(Image.fromarray(matte))
            mask = Image.fromarray((matte > 180).astype(np.uint8)*255)
            bounds = mask.getbbox()
            if bounds is None:
                raise ValueError(f"Empty cel at row {row+1}, column {column+1}")
            image = image.crop(bounds)
            _, xs = np.nonzero(np.asarray(image.getchannel("A"))[:50] > 180)
            center = float(np.median(xs))
            yield image, center


def compose(cel, center, scale=1.76, travel=0):
    factor = 3
    canvas = Image.new("RGB", (3840, 2160), "#f3eade")
    ImageDraw.Draw(canvas).rectangle((0, 620 * factor, 3840, 2160), fill="#e9ddce")
    shadow = Image.new("RGBA", (240 * factor, 90 * factor))
    ImageDraw.Draw(shadow).ellipse((30 * factor, 30 * factor, 210 * factor, 51 * factor),
                                   fill=(87, 59, 50, 58))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8 * factor))
    canvas.paste(shadow, ((520 + travel) * factor, 616 * factor), shadow.getchannel("A"))
    scale *= factor
    cel = cel.resize((round(cel.width * scale), round(cel.height * scale)),
                     Image.Resampling.LANCZOS)
    canvas.paste(cel, (round((640 + travel) * factor - center * scale),
                       655 * factor - cel.height), cel)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sheet", "audio", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--inbetweens", type=Path)
    parser.add_argument("--mirror-inbetween", type=int, action="append", default=[],
                        help="Zero-based in-between cel index to mirror when correcting a turn")
    parser.add_argument("--smooth", action="store_true",
                        help="Motion-interpolate the drawings to 60 fps")
    args = parser.parse_args()
    keys = list(extract_cells(args.sheet))
    if args.inbetweens:
        extras = list(extract_cells(args.inbetweens))
        for index in args.mirror_inbetween:
            if not 0 <= index < len(extras):
                parser.error("in-between index out of range")
            cel, center = extras[index]
            extras[index] = (cel.transpose(Image.Transpose.FLIP_LEFT_RIGHT), cel.width-1-center)
        # Key cels stay at the original 5-frame anchors. New drawings fill the holds.
        schedule = [(cel, hold) for key, extra in zip(keys, extras)
                    for cel, hold in ((key, 2), (extra, 3))]
    else:
        schedule = [(key, 5) for key in keys]
    if args.smooth:
        # The two drawings in each 5-frame group are evenly spaced before interpolation.
        schedule = [(cel, 1) for cel, _ in schedule]
        # Provide the interpolator look-ahead at the end of the final held cel.
        schedule += [(schedule[-1][0], 3)]
    input_fps = len(keys) * (2 if args.inbetweens else 1) / 2 if args.smooth else 30
    filters = (["-vf", "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"]
               if args.smooth else [])
    temp = args.output.with_name(args.output.stem + ".tmp.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x720", "-framerate", str(input_fps), "-i", "pipe:0",
               "-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0",
               "-t", "2", *filters, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-movflags", "+faststart", str(temp)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for (cel, center), hold in schedule:
            pixels = compose(cel, center).tobytes()
            for _ in range(hold):
                encoder.stdin.write(pixels)
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("FFmpeg failed to encode the 2D sample")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
