const poses = [
  // Seconds, weight shift, body turn, left arm, right arm, knee lift.
  [0, 0, -0.12, 0.18, 0.22, 0],
  [0.2, -0.056, -0.18, 0.30, 0.39, 0.07],
  [0.4, -0.1, 0.02, 0.56, 0.34, 0.33],
  [0.6, -0.034, 0.16, 0.76, 0.56, 0.1],
  [0.8, 0.044, 0.04, 1.59, 1.32, 0],
  [1.0, 0.094, -0.12, 1.12, 0.88, 0.19],
  [1.2, 0.025, -0.21, 1.35, 1.47, 0.05],
  [1.4, -0.047, -0.4, 0.53, 0.58, 0],
  [1.6, -0.074, -0.46, 0.29, 0.62, 0.23],
  [1.8, -0.033, -0.29, 0.38, 0.49, 0.12],
  [2.0, 0, -0.13, 0.22, 0.29, 0]
];

export function applyOpeningPose(joints, time) {
  const seconds = Math.max(0, Math.min(time, 2));
  const index = poses.findIndex((pose, i) => i > 0 && seconds <= pose[0]);
  const before = poses[index - 1];
  const after = poses[index];
  const fraction = (seconds - before[0]) / (after[0] - before[0]);
  const blend = fraction * fraction * (3 - 2 * fraction);
  const [, shift, turn, left, right, lift] = before.map((value, i) => value + (after[i] - value) * blend);
  joints.root.position.x = shift;
  joints.hips.position.y = 0.92 - Math.abs(shift) * 0.11;
  joints.hips.rotation.y = turn;
  joints.spine.rotation.z = -shift * 1.45;
  joints.head.rotation.y = -turn * 0.48;
  joints.skirt.rotation.z = -shift * 1.2 + Math.sin(seconds * 11) * 0.04;
  joints.leftShoulder.rotation.set(-0.12, 0, left);
  joints.rightShoulder.rotation.set(-0.14, 0, -right);
  joints.leftElbow.rotation.x = -0.22 - (1.55 - left) * 0.42;
  joints.rightElbow.rotation.x = -0.22 - (1.55 - right) * 0.42;
  const leftLift = lift * Math.max(0, -shift) * 10;
  const rightLift = lift * Math.max(0, shift) * 10;
  joints.leftHip.rotation.x = -leftLift;
  joints.rightHip.rotation.x = -rightLift;
  joints.leftKnee.rotation.x = leftLift * 1.55;
  joints.rightKnee.rotation.x = rightLift * 1.55;
}
