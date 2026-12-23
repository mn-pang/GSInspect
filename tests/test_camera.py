import numpy as np

from gsinspect.render.camera import (camera_pose_from_yaw_pitch,
                                     camera_pose_look_at,
                                     intrinsics, project_points)


def test_projection_center_and_vertical():
    K = intrinsics(75.0, 640, 480)
    pose = camera_pose_from_yaw_pitch([0, 0, 0], 0.0, 0.0)
    points = np.array([[5.0, 0.0, 0.0],
                       [5.0, 0.0, 1.0],
                       [5.0, 0.0, -1.0]])
    u, v, z = project_points(pose, points, K)
    assert abs(u[0] - 320) < 1e-9
    assert abs(v[0] - 240) < 1e-9
    assert abs(z[0] - 5.0) < 1e-9
    # Points straight above/below stay on the vertical centre line.
    assert abs(u[1] - u[0]) < 1e-9 and abs(u[2] - u[0]) < 1e-9
    assert v[1] < 240 < v[2]


def test_yaw_moves_content_right():
    K = intrinsics(75.0, 640, 480)
    point = np.array([[5.0, 0.0, 0.0]])
    u0, _, _ = project_points(camera_pose_from_yaw_pitch([0, 0, 0], 0.0, 0.0),
                              point, K)
    u1, _, _ = project_points(camera_pose_from_yaw_pitch([0, 0, 0], 10.0, 0.0),
                              point, K)
    assert u1[0] > u0[0]


def test_look_at_projects_target_to_center():
    center = np.array([1.0, 2.0, 3.0])
    target = np.array([4.0, 2.0, 3.0])
    pose = camera_pose_look_at(center, target)
    K = intrinsics(75.0, 640, 480)
    u, v, z = project_points(pose, target[None], K)
    assert abs(u[0] - 320) < 1e-9
    assert abs(v[0] - 240) < 1e-9
    assert abs(z[0] - 3.0) < 1e-9
