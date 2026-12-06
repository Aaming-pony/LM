"""Track 33 pose landmarks per dance frame using local MediaPipe."""
import argparse
import csv
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image


def landmarks(points):
    return [[round(p.x, 6), round(p.y, 6), round(p.z, 6),
             round(p.visibility, 4)] for p in points]


def track(index, model):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    timestamp = -1
    with (index.open(encoding="utf-8", newline="") as source,
          mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector):
        for row in csv.DictReader(source):
            if row["section"] != "dance":
                continue
            seconds = float(row["source_seconds"])
            timestamp = max(timestamp + 1, round(seconds * 1000))
            with Image.open(index.parent / row['file']) as source_image:
                rgb = np.asarray(source_image.convert('RGB'))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, timestamp)
            yield {
                "frame": int(row["frame"]),
                "seconds": seconds,
                "pixels_normalized": landmarks(result.pose_landmarks[0]) if result.pose_landmarks else None,
                "world": landmarks(result.pose_world_landmarks[0]) if result.pose_world_landmarks else None,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    frames = list(track(options.index, options.model))
    detected = sum(frame["world"] is not None for frame in frames)
    if not detected:
        raise SystemExit("No poses detected")
    output = options.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text(json.dumps({"frames": frames}, separators=(",", ":")), encoding="utf-8")
    temp.replace(output)
    print(f"Detected {detected}/{len(frames)} frames")


if __name__ == "__main__":
    main()
