import numpy as np

from gsinspect.planning.orbit import evaluate_target
from gsinspect.scene.freespace import FreeSpace
from gsinspect.tools import TOOL_REGISTRY


class FakeRenderer:
    def __init__(self, depth_value: float, alpha_value: float = 1.0):
        self.depth_value = depth_value
        self.alpha_value = alpha_value

    def render(self, poses, width, height, fov_deg):
        m = len(poses)
        return {
            "rgb": np.zeros((m, height, width, 3), dtype=np.float32),
            "depth": np.full((m, height, width), self.depth_value,
                             dtype=np.float32),
            "alpha": np.full((m, height, width), self.alpha_value,
                             dtype=np.float32),
        }


def _freespace(free=True):
    grid = np.full((200, 200), bool(free))
    return FreeSpace(free=grid, outline=grid, obstacles=~grid,
                     discarded_cells=0,
                     origin=np.array([-2.0, -2.0, 0.0]), voxel_size=0.02)


def _target():
    return {"id": "o01", "name": "box", "center": [0.0, 0.0, 0.5],
            "extent": [0.2, 0.2, 0.2]}


def _cfg(z_range=(0.15, 0.95)):
    return {
        "render": {"fov_deg": 75.0, "alpha_threshold": 0.05},
        "planning": {
            "orbit_n_azimuth": 8,
            "orbit_elevations_deg": [-15.0, 0.0, 15.0],
            "radius_factor": 1.5,
            "radius_factor_range": [1.5, 3.5],
            "radius_retry_steps": 3,
            "min_distance_h": 0.15,
            "reach_z_range_h": list(z_range),
            "occlusion_visibility_min": 0.5,
            "occlusion_depth_tol_h": 0.05,
            "occlusion_render_resolution": [64, 48],
        },
    }


def test_candidates_lie_on_sphere_and_look_at_target():
    target = _target()
    accepted, entries, counts = evaluate_target(
        target, _cfg(), _freespace(), FakeRenderer(100.0).render,
        azimuths_deg=[0.0, 90.0, 180.0, 270.0], elevations_deg=[0.0])
    assert counts["accepted"] == 4 and len(entries) == 4
    centre = np.asarray(target["center"])
    for candidate in accepted:
        position = np.asarray(candidate["center"] if isinstance(candidate, dict)
                              else candidate.center, dtype=float)
        pose = np.asarray(candidate["pose"] if isinstance(candidate, dict)
                          else candidate.pose, dtype=float)
        distance = float(np.linalg.norm(position - centre))
        assert abs(distance - candidate.distance) < 1e-9
        forward = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        expected = (centre - position) / np.linalg.norm(centre - position)
        assert float(forward @ expected) > 0.999
        assert np.allclose(pose[:3, 3], position)


def test_candidates_outside_freespace_rejected():
    _, entries, counts = evaluate_target(
        _target(), _cfg(), _freespace(free=False), FakeRenderer(100.0).render,
        azimuths_deg=[0.0, 90.0, 180.0, 270.0], elevations_deg=[0.0])
    assert counts["unreachable_freespace"] == 4
    assert all(entry.reason == "unreachable_freespace" for entry in entries)


def test_candidates_outside_z_range_rejected():
    _, entries, counts = evaluate_target(
        _target(), _cfg(z_range=(0.9, 0.95)),
        _freespace(), FakeRenderer(100.0).render,
        azimuths_deg=[0.0, 90.0], elevations_deg=[0.0, 15.0])
    assert counts["unreachable_z"] == 4
    assert all(entry.reason == "unreachable_z" for entry in entries)


def test_plate_between_camera_and_target_is_occluded():
    _, entries, counts = evaluate_target(
        _target(), _cfg(), _freespace(), FakeRenderer(0.1).render,
        azimuths_deg=[0.0, 90.0], elevations_deg=[0.0])
    assert counts["occluded"] == 2
    assert all(entry.visibility == 0.0 for entry in entries)


def test_clear_line_of_sight_is_visible():
    accepted, entries, counts = evaluate_target(
        _target(), _cfg(), _freespace(), FakeRenderer(100.0).render,
        azimuths_deg=[0.0, 90.0], elevations_deg=[0.0])
    assert counts["accepted"] == 2
    assert all(entry.visibility >= 0.5 for entry in accepted)


def test_evaluation_is_repeatable():
    kwargs = dict(azimuths_deg=[0.0, 90.0, 180.0, 270.0],
                  elevations_deg=[-15.0, 0.0, 15.0])
    first = evaluate_target(_target(), _cfg(), _freespace(),
                            FakeRenderer(100.0).render, **kwargs)
    second = evaluate_target(_target(), _cfg(), _freespace(),
                             FakeRenderer(100.0).render, **kwargs)
    assert [entry.to_dict() for entry in first[1]] == \
           [entry.to_dict() for entry in second[1]]


def test_tool_registry_entries():
    assert set(TOOL_REGISTRY) == {
        "orbit", "look_from", "zoom", "show_depth", "depth_layers",
        "cross_view_check", "planarity", "primitive_stats",
        "record_finding", "close_target"}
    assert TOOL_REGISTRY["orbit"]["schema"]["parameters"]["required"] == \
        ["target_id"]
    assert TOOL_REGISTRY["look_from"]["schema"]["parameters"]["required"] == \
        ["target_id", "azimuth", "elevation"]
    assert TOOL_REGISTRY["zoom"]["schema"]["parameters"]["required"] == \
        ["view_id", "bbox"]
    assert TOOL_REGISTRY["depth_layers"]["schema"]["parameters"]["required"] \
        == ["view_id", "bbox"]
    assert TOOL_REGISTRY["record_finding"]["schema"]["parameters"]["required"] \
        == ["target_id", "type", "severity", "status",
            "evidence_views", "hypothesis"]
