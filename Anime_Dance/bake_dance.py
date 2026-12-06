"""Bake tracked dance into a Blender armature and save a .blend file."""
import json
from bisect import bisect_right
from pathlib import Path
import sys

import bpy
from mathutils import Vector


CHAINS = {
    "spine": ("hips", "shoulders", None),
    "neck": ("shoulders", "head", "spine"),
    "upper_arm.L": (11, 13, "spine"),
    "forearm.L": (13, 15, "upper_arm.L"),
    "upper_arm.R": (12, 14, "spine"),
    "forearm.R": (14, 16, "upper_arm.R"),
    "thigh.L": (23, 25, None),
    "shin.L": (25, 27, "thigh.L"),
    "foot.L": (27, 31, "shin.L"),
    "thigh.R": (24, 26, None),
    "shin.R": (26, 28, "thigh.R"),
    "foot.R": (28, 32, "shin.R"),
}


def positions(world):
    points = {i: Vector((p[0], p[2], -p[1])) for i, p in enumerate(world)}
    points["hips"] = (points[23] + points[24]) / 2
    points["shoulders"] = (points[11] + points[12]) / 2
    points["head"] = (points[7] + points[8]) / 2
    return {name: point - points["hips"] for name, point in points.items()}


def root_xy(frame):
    points = frame["pixels_normalized"]
    return Vector(((points[23][0] + points[24][0]) / 2 * 720 / 1280,
                   -(points[23][1] + points[24][1]) / 2))


def root_floor(reference):
    points = reference["pixels_normalized"]
    return max(points[i][1] for i in (27, 28, 29, 30, 31, 32)) + root_xy(reference).y


def sample(frames, times, seconds):
    index = bisect_right(times, seconds)
    first, last = max(0, index - 1), min(len(frames) - 1, index)
    weight = (seconds - times[first]) / (times[last] - times[first]) if first != last else 0
    left, right = frames[first], frames[last]
    a, b = positions(left["world"]), positions(right["world"])
    return {name: a[name].lerp(b[name], weight) for name in a}, root_xy(left).lerp(root_xy(right), weight)


def bake(source, output):
    all_frames = json.loads(source.read_text(encoding="utf-8"))["frames"]
    frames = [frame for frame in all_frames if frame["world"]]
    if not frames:
        raise ValueError("No tracked frames")
    times = [frame["seconds"] for frame in frames]
    reference = frames[0]
    rest = positions(reference["world"])
    origin = root_xy(reference)
    scale = max(0.4, abs(min(rest[i].z for i in (27, 28, 31, 32)))) / max(0.1, root_floor(reference))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    rig.name = "Dance mocap"
    rig.show_in_front = True
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    bones.remove(bones[0])
    created = {}
    for name, (start, end, parent) in CHAINS.items():
        bone = bones.new(name)
        bone.head, bone.tail = rest[start], rest[end]
        if parent:
            bone.parent = created[parent]
        created[name] = bone
    bpy.ops.object.mode_set(mode="POSE")
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = len(all_frames)
    previous_rotations = {}
    for frame in range(scene.frame_start, scene.frame_end + 1):
        points, hip = sample(frames, times, (frame - 1) / 30)
        root = (hip - origin) * scale
        rig.location = (root.x, 0, root.y - min(rest[i].z for i in (27, 28, 31, 32)))
        rig.keyframe_insert(data_path="location", frame=frame, group="Screen-space root")
        for name, (start, end, _) in CHAINS.items():
            bone = rig.pose.bones[name]
            delta = points[end] - points[start]
            direction = delta if delta.length > 1e-5 else rest[end] - rest[start]
            alignment = (rest[end] - rest[start]).rotation_difference(direction)
            matrix = (alignment.to_matrix() @ bone.bone.matrix_local.to_3x3()).to_4x4()
            matrix.translation = points[start]
            bone.matrix = matrix
            rotation = bone.rotation_quaternion.copy()
            previous = previous_rotations.get(name)
            if previous is not None and rotation.dot(previous) < 0:
                rotation.negate()
                bone.rotation_quaternion = rotation
            previous_rotations[name] = rotation
            bpy.context.view_layer.update()
            for channel in ("location", "rotation_quaternion"):
                bone.keyframe_insert(data_path=channel, frame=frame, group=name)
    bpy.ops.object.mode_set(mode="OBJECT")
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()))
    print(f"Saved {len(all_frames)} frames at 30 fps: {output}")


if __name__ == "__main__":
    source, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    bake(source, output)
