"""Camera construction in the canonical frame.

Convention: OpenCV camera axes, x right, y down, z forward.
A pose is a 4x4 camera-to-world matrix.  Yaw is measured about +z, yaw=0
looking along +x, increasing counter-clockwise when viewed from above;
pitch is positive upwards.
"""

from __future__ import annotations

import math

import numpy as np

WORLD_UP = np.array([0.0, 0.0, 1.0])


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return v / n


def camera_pose_from_yaw_pitch(center, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Build a roll-free camera pose (camera-to-world) in the canonical frame."""
    center = np.asarray(center, dtype=np.float64).reshape(3)
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    forward = np.array(
        [math.cos(pitch) * math.cos(yaw),
         math.cos(pitch) * math.sin(yaw),
         math.sin(pitch)],
        dtype=np.float64,
    )
    z_cam = _normalize(forward)
    x_cam = np.cross(z_cam, WORLD_UP)
    if np.linalg.norm(x_cam) < 1e-8:
        # Looking (nearly) straight up/down: keep yaw as the roll reference.
        x_cam = np.array([math.cos(yaw + math.pi / 2),
                          math.sin(yaw + math.pi / 2), 0.0])
    x_cam = _normalize(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.stack([x_cam, y_cam, z_cam], axis=1)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = R
    pose[:3, 3] = center
    return pose


def camera_pose_look_at(center, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Build a camera pose looking from ``center`` at ``target`` (canonical)."""
    center = np.asarray(center, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = _normalize(np.asarray(up, dtype=np.float64).reshape(3))
    z_cam = _normalize(target - center)
    x_cam = np.cross(z_cam, up)
    if np.linalg.norm(x_cam) < 1e-8:
        # Degenerate: forward parallel to up. Reuse the yaw/pitch convention.
        yaw = math.degrees(math.atan2(z_cam[1], z_cam[0]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, z_cam[2]))))
        return camera_pose_from_yaw_pitch(center, yaw, pitch)
    x_cam = _normalize(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.stack([x_cam, y_cam, z_cam], axis=1)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = R
    pose[:3, 3] = center
    return pose


def intrinsics(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole K with square pixels and principal point at the image centre."""
    focal = (width / 2.0) / math.tan(math.radians(float(fov_deg)) / 2.0)
    return np.array([[focal, 0.0, width / 2.0],
                     [0.0, focal, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def project_points(pose: np.ndarray, points: np.ndarray, K: np.ndarray):
    """Project canonical points into a canonical camera pose.

    Returns (u, v, z) where z is camera-space depth; points behind the
    camera have z <= 0.
    """
    pose = np.asarray(pose, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    R, C = pose[:3, :3], pose[:3, 3]
    p_cam = (R.T @ (points - C).T).T
    z = p_cam[:, 2]
    safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
    u = K[0, 0] * p_cam[:, 0] / safe + K[0, 2]
    v = K[1, 1] * p_cam[:, 1] / safe + K[1, 2]
    return u, v, z


def rotation_matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a normalized wxyz quaternion."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)
