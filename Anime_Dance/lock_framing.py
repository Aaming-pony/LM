"""Normalize full-cel composition using the visible crown and support line."""
import argparse
import json
from math import floor
from pathlib import Path

import numpy as np
from PIL import Image


def detect_crown(pose):
    # This palette matches the brown hair of this character. A scarlet
    # sleeve, bare hand, and isolated outline pixels must not set the crown.
    scan_height = round(pose.height * 0.34)
    red, green, blue, alpha = np.moveaxis(
        np.asarray(pose.crop((0, 0, pose.width, scan_height)).convert('RGBA')),
        -1, 0,
    )
    hair = (
        (alpha > 200) & (42 < red) & (red < 180)
        & (0.60 * red < green) & (green < 0.95 * red)
        & (0.72 * green < blue) & (blue < 1.12 * green)
    )
    rows = np.flatnonzero(hair.sum(axis=1) >= pose.height * 0.038)
    if not rows.size:
        raise ValueError('No crown found in the upper part of the drawing')
    return max(0, int(rows[0]) - 8)


def max_jump(heights):
    return max(abs(right - left) for left, right in zip(heights, heights[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'revision', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--floor-y', type=int, default=1965)
    parser.add_argument('--top-margin', type=int, default=30)
    parser.add_argument('--target-height', type=int, default=1650)
    args = parser.parse_args()
    frames = json.loads((args.revision / 'frames.json').read_text(encoding='utf-8'))
    if len(frames) < 2:
        raise ValueError('At least two cels are required')

    before = []
    heights = []
    extents = []
    for frame in frames:
        filename = frame['file']
        path = args.revision / 'cels' / filename
        if not path.is_file():
            path = args.base / 'cels' / filename
        with Image.open(path) as board:
            pose = board.crop(tuple(frame['art_box']))
        try:
            crown = detect_crown(pose)
        except ValueError as error:
            raise ValueError(f'{filename}: {error}') from error
        height = pose.height - crown
        before.append(height * frame['display_scale'])
        heights.append(height)
        extents.append(pose.height)

    usable_height = args.floor_y - args.top_margin
    if usable_height < 1 or args.target_height < 1:
        raise ValueError('The figure height and drawable area must be positive')
    target = min(args.target_height, floor(min(
        usable_height * height / extent
        for height, extent in zip(heights, extents, strict=True)
    )))
    after = []
    for frame, height, extent in zip(frames, heights, extents, strict=True):
        scale = target / height
        frame['figure_height'] = height
        frame['display_scale'] = scale
        frame['fixed_screen_height'] = target
        frame.pop('scale_correction', None)
        after.append(round(extent * scale) - round((extent - height) * scale))
    args.output.write_text(json.dumps(frames, indent=2) + '\n', encoding='utf-8')
    print(f'{len(frames)} cels, {target}px crown-to-support height')
    print(f'Max adjacent crown-to-support jump: {max_jump(before):.1f}px -> {max_jump(after)}px')
    print(f'Minimum top margin: {args.floor_y - max(round(e * target / h) for e, h in zip(extents, heights))}px')


if __name__ == '__main__':
    main()
