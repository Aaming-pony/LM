"""Animate the approved character drawings from tracked dance landmarks."""
import argparse
import json
import subprocess
from bisect import bisect_right
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay


SHEETS = (
    ("character-opening.png", (0, 12, 24, 36, 48, 59), 6, 1),
    ("character-dance.png", (79, 144, 190, 295, 316, 373, 428, 521, 597), 5, 2),
)
JOINTS = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32)
ANCHORS = np.array([(x, y) for x, y in ((0,0),(.5,0),(1,0),(0,.5),(1,.5),(0,1),(.5,1),(1,1))])
SIZE = (960, 540)


def positions(frame):
    return np.asarray(frame["pixels_normalized"], dtype=np.float32)[list(JOINTS)]


def artwork(sheet, key, column, row, columns, rows, detector):
    with Image.open(sheet) as image:
        w, h = image.size
        boundaries = (0, 338, 750, 1128, 1490, 1850, 2172) if columns == 6 else None
        left = round(w*boundaries[column]/2172) if boundaries else round(w*column/columns)
        right = round(w*boundaries[column+1]/2172) if boundaries else round(w*(column+1)/columns)
        tile = image.crop((left, round(h*row/rows),
                           right, round(h*(row+0.951)/rows)))
        rgb = np.array(tile.convert("RGB"))
    # Keep the dark costume, skin and linework and remove the ivory sheet.
    strength = np.clip((245.0 - rgb.min(axis=2)) / 52, 0, 1)
    mask = (strength > 0.34).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    silhouette = cv2.dilate((labels == main).astype("uint8"), np.ones((7, 7), np.uint8))
    alpha = np.clip(strength * 2.3, 0, 1) * silhouette
    x, y, tw, th, _ = stats[main]
    x0, y0 = max(0, x-8), max(0, y-8)
    x1, y1 = min(rgb.shape[1], x+tw+8), min(rgb.shape[0], y+th+8)
    rgba = np.dstack((rgb, (alpha*255).astype("uint8")))[y0:y1, x0:x1]
    scale = 440 / rgba.shape[0]
    rgba = cv2.resize(rgba, (round(rgba.shape[1]*scale), 440), interpolation=cv2.INTER_AREA)
    h, w = rgba.shape[:2]
    canvas = np.zeros((SIZE[1], SIZE[0], 4), dtype="uint8")
    ox, oy = (SIZE[0]-w)//2, 58
    canvas[oy:oy+h, ox:ox+w] = rgba
    # Detect the drawn joints on a centered, opaque version of this same cutout.
    region = canvas[:, SIZE[0]//2-240:SIZE[0]//2+240]
    blend = region[:, :, 3:4].astype("float32") / 255
    probe = (region[:, :, :3]*blend + 247*(1-blend)).astype("uint8")
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=probe))
    if not result.pose_landmarks:
        return canvas, None
    points = result.pose_landmarks[0]
    joints = np.array([(points[i].x*480 + SIZE[0]//2-240, points[i].y*SIZE[1])
                       for i in JOINTS], dtype=np.float32)
    return canvas, joints


def load_cards(directory, model):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        min_pose_detection_confidence=0.3,
    )
    cards = {}
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        for name, keys, columns, rows in SHEETS:
            # Full-dance sheet's first cell is superseded by the denser opening sheet.
            offset = int(rows == 2)
            for index, key in enumerate(keys, offset):
                cards[key] = artwork(directory/name, key, index%columns, index//columns,
                                     columns, rows, detector)
    return cards


def motion(card, joints, reference, observed, travel):
    if joints is None:
        transform = np.float32([[1, 0, travel[0]], [0, 1, travel[1]]])
        return cv2.warpAffine(card, transform, SIZE)
    torso = np.linalg.norm(reference[3:5, :2].mean(axis=0)*[720,1280] -
                           reference[9:11, :2].mean(axis=0)*[720,1280])
    local = np.linalg.norm(joints[3:5].mean(axis=0)-joints[9:11].mean(axis=0))
    delta = (observed[:, :2]-reference[:, :2])*[720,1280]
    hip = delta[9:11].mean(axis=0)
    visibility = np.clip((np.minimum(observed[:, 3], reference[:, 3])-.35)/.45, 0, 1)
    delta = np.clip((delta-hip)*local/max(65,torso), -48, 48)*visibility[:,None] + travel
    # Outer anchors keep every warp defined while the interior follows the joints.
    border = ANCHORS * np.array(SIZE)
    torso_guides = (joints[[3, 4, 9, 10]].mean(axis=0) + np.array([[-120, 0],[120, 0],[0,-165],[0,235]]))
    source = np.vstack((joints, torso_guides, border)).astype("float32")
    target = np.vstack((joints+delta, torso_guides+travel, border)).astype("float32")
    out = np.zeros_like(card)
    for ids in Delaunay(source).simplices:
        src, dst = source[ids], target[ids]
        x,y,w,h = cv2.boundingRect(dst)
        x0,y0,x1,y1 = max(0,x),max(0,y),min(SIZE[0],x+w),min(SIZE[1],y+h)
        if x1<=x0 or y1<=y0:
            continue
        polygon = dst-np.array([x0,y0],dtype="float32")
        matrix = cv2.getAffineTransform(src, polygon)
        patch = cv2.warpAffine(card, matrix, (x1-x0,y1-y0))
        mask = np.zeros((y1-y0,x1-x0),dtype="uint8")
        cv2.fillConvexPoly(mask, np.rint(polygon).astype("int32"), 1)
        target_patch = out[y0:y1,x0:x1]
        keep = (mask != 0) & (patch[:,:,3] > target_patch[:,:,3])
        target_patch[keep] = patch[keep]
    return out


def render(frames, cards, output, audio):
    by_id = {f["frame"]:positions(f) for f in frames}
    ids = sorted(cards)
    base = by_id[ids[0]][9:11,:2].mean(axis=0)
    bg = np.empty((SIZE[1], SIZE[0], 3),dtype="uint8")
    bg[:] = (246, 239, 228)
    temp = output.with_name(output.stem + ".tmp.mp4")
    command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size",
               f"{SIZE[0]}x{SIZE[1]}","-framerate","30","-i","-","-i",str(audio),
               "-map","0:v:0","-map","1:a:0","-t",str(len(frames)/30),
               "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-movflags","+faststart",str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for row in frames:
            number = row["frame"]
            midpoints = [(a+b)//2 for a,b in zip(ids,ids[1:])]
            slot = bisect_right(midpoints, number)
            observed = by_id[number]
            travel = np.clip((observed[9:11,:2].mean(axis=0)-base)*[560,430],-115,115)
            key = ids[slot]
            layers = [(key, 1.0)]
            if slot and number == midpoints[slot-1]:
                ratio = 0.5
                layers = [(ids[slot-1], 1-ratio), (key, ratio)]
            composed = np.zeros(bg.shape,dtype=np.float32)
            for key, ratio in layers:
                card, joints = cards[key]
                layer = motion(card, joints, by_id[key], observed, travel)
                alpha = layer[:,:,3:4].astype(np.float32)/255
                composed += ratio*(layer[:,:,:3]*alpha+bg*(1-alpha))
            encoder.stdin.write(composed.astype("uint8").tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("Could not encode character preview")
    temp.replace(output)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("poses", "art", "model", "audio", "output"):
        args.add_argument(name,type=Path)
    args.add_argument("--frames",type=int)
    options = args.parse_args()
    frames = json.loads(options.poses.read_text(encoding="utf-8"))["frames"]
    cards = load_cards(options.art, options.model)
    print(f"Detected joints on {sum(p is not None for _,p in cards.values())}/{len(cards)} illustrations",flush=True)
    render(frames[:options.frames], cards, options.output, options.audio)


if __name__ == "__main__":
    main()
