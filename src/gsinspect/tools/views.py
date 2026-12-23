"""Render planned candidate views and save RGB/depth/alpha for the agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..naming import safe_filename_component
from ..planning.candidates import Candidate
from ..planning.occlusion import sample_points
from ..render.camera import intrinsics, project_points
from .base import ToolContext


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(path)


def _save_alpha(path: Path, alpha: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)).save(path)


def _relative(path: Path, run_dir: Path) -> str:
    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


def geometry_visibility(pose: np.ndarray, target: dict[str, Any],
                        depth: np.ndarray, alpha: np.ndarray,
                        width: int, height: int, fov_deg: float,
                        depth_tol_h: float,
                        alpha_threshold: float) -> tuple[float, tuple[float, float]]:
    """Fraction of the nine target samples visible in a rendered view.

    Also returns the projected target-centre pixel used for VLM crops.
    """
    points = sample_points(target["center"], target["extent"])
    K = intrinsics(fov_deg, width, height)
    u, v, z = project_points(pose, points, K)
    visible = 0
    for ui, vi, zi in zip(u, v, z):
        if zi <= 0:
            continue
        iu = int(round(float(ui)))
        iv = int(round(float(vi)))
        if iu < 0 or iv < 0 or iu >= width or iv >= height:
            continue
        if float(alpha[iv, iu]) < alpha_threshold:
            visible += 1
            continue
        rendered = float(depth[iv, iu])
        if not np.isfinite(rendered) or rendered >= zi - depth_tol_h:
            visible += 1
    centre = (float(u[0]), float(v[0]))
    return visible / float(points.shape[0]), centre


def render_accepted_views(ctx: ToolContext,
                          accepted: list[Candidate],
                          target: dict[str, Any], target_id: str,
                          *, purpose: str = "orbit",
                          width: int | None = None,
                          height: int | None = None,
                          ) -> tuple[list[dict[str, Any]],
                                     dict[str, dict[str, np.ndarray]]]:
    """Render accepted candidates, save images, register views.

    Returns compact view dicts and the raw RGB/depth/alpha arrays keyed by
    final view id (arrays are never serialised).
    """
    if not accepted:
        return [], {}
    tools_cfg = ctx.cfg.get("tools", {})
    planning = ctx.cfg.get("planning", {})
    width = int(width if width is not None
                else tools_cfg.get("orbit_render_width",
                                   planning.get("orbit_render_width", 640)))
    height = int(height if height is not None
                 else planning.get("orbit_render_height", 480))
    fov = float(ctx.cfg["render"]["fov_deg"])
    alpha_threshold = float(ctx.cfg["render"].get("alpha_threshold", 0.05))
    depth_tol = float(planning.get("occlusion_depth_tol_h", 0.05))

    poses = np.stack([np.asarray(candidate.pose, dtype=np.float64)
                      for candidate in accepted])
    rendered = ctx.renderer.render(poses, width, height, fov)

    view_dir = (Path(ctx.out_dir) / "views"
                / safe_filename_component(target_id))
    views: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for index, candidate in enumerate(accepted):
        label = candidate.label or f"v{index:02d}"
        safe_label = safe_filename_component(label)
        rgb_path = view_dir / f"{safe_label}_rgb.png"
        depth_path = view_dir / f"{safe_label}_depth.npz"
        alpha_path = view_dir / f"{safe_label}_alpha.png"
        rgb = rendered["rgb"][index]
        depth = rendered["depth"][index]
        alpha = rendered["alpha"][index]
        _save_rgb(rgb_path, rgb)
        np.savez_compressed(depth_path, depth=depth.astype(np.float32))
        _save_alpha(alpha_path, alpha)

        visibility, centre = geometry_visibility(
            np.asarray(candidate.pose, dtype=np.float64), target,
            depth, alpha, width, height, fov, depth_tol, alpha_threshold)

        view = {
            "id": f"{target_id}_{label}",
            "pose": candidate.pose,
            "fov": fov,
            "purpose": purpose,
            "target_id": target_id,
            "images": {
                "rgb": _relative(rgb_path, ctx.run_dir),
                "depth": _relative(depth_path, ctx.run_dir),
                "alpha": _relative(alpha_path, ctx.run_dir),
            },
            "width": width,
            "height": height,
            "azimuth_deg": candidate.azimuth_deg,
            "elevation_deg": candidate.elevation_deg,
            "radius_factor": candidate.radius_factor,
            "distance": candidate.distance,
            "geometry_visibility": float(visibility),
            "target_centre_px": [float(centre[0]), float(centre[1])],
        }
        if ctx.scene_state is not None:
            view = ctx.scene_state.register_view(view)
        if ctx.session is not None:
            ctx.session.add_view(view)
            ctx.session.record_direction(candidate.azimuth_deg,
                                         candidate.elevation_deg,
                                         str(view["id"]))
        views.append(view)
        arrays[str(view["id"])] = {
            "rgb": rgb, "depth": depth, "alpha": alpha,
        }
    return views, arrays


def render_single_pose(ctx: ToolContext, pose: np.ndarray,
                       target: dict[str, Any], target_id: str, label: str,
                       *, purpose: str, fov_deg: float,
                       azimuth_deg: float | None = None,
                       elevation_deg: float | None = None,
                       radius_factor: float | None = None,
                       distance: float | None = None,
                       width: int | None = None,
                       height: int | None = None,
                       ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Render one pose with an explicit fov (used by zoom)."""
    tools_cfg = ctx.cfg.get("tools", {})
    planning = ctx.cfg.get("planning", {})
    width = int(width if width is not None
                else tools_cfg.get("orbit_render_width",
                                   planning.get("orbit_render_width", 640)))
    height = int(height if height is not None
                 else planning.get("orbit_render_height", 480))
    alpha_threshold = float(ctx.cfg["render"].get("alpha_threshold", 0.05))
    depth_tol = float(planning.get("occlusion_depth_tol_h", 0.05))
    pose = np.asarray(pose, dtype=np.float64)
    rendered = ctx.renderer.render(pose[None], width, height, fov_deg)
    rgb = rendered["rgb"][0]
    depth = rendered["depth"][0]
    alpha = rendered["alpha"][0]

    view_dir = (Path(ctx.out_dir) / "views"
                / safe_filename_component(target_id))
    safe_label = safe_filename_component(label)
    rgb_path = view_dir / f"{safe_label}_rgb.png"
    depth_path = view_dir / f"{safe_label}_depth.npz"
    alpha_path = view_dir / f"{safe_label}_alpha.png"
    _save_rgb(rgb_path, rgb)
    np.savez_compressed(depth_path, depth=depth.astype(np.float32))
    _save_alpha(alpha_path, alpha)
    visibility, centre = geometry_visibility(
        pose, target, depth, alpha, width, height, fov_deg,
        depth_tol, alpha_threshold)
    view = {
        "id": f"{target_id}_{label}",
        "pose": pose.tolist(),
        "fov": float(fov_deg),
        "purpose": purpose,
        "target_id": target_id,
        "images": {
            "rgb": _relative(rgb_path, ctx.run_dir),
            "depth": _relative(depth_path, ctx.run_dir),
            "alpha": _relative(alpha_path, ctx.run_dir),
        },
        "width": width,
        "height": height,
        "azimuth_deg": azimuth_deg,
        "elevation_deg": elevation_deg,
        "radius_factor": radius_factor,
        "distance": distance,
        "geometry_visibility": float(visibility),
        "target_centre_px": [float(centre[0]), float(centre[1])],
    }
    if ctx.scene_state is not None:
        view = ctx.scene_state.register_view(view)
    if ctx.session is not None:
        ctx.session.add_view(view)
        ctx.session.record_direction(azimuth_deg, elevation_deg, str(view["id"]))
    return view, {"rgb": rgb, "depth": depth, "alpha": alpha}


def compact_view(view: dict[str, Any]) -> dict[str, Any]:
    """Trim a view record for the model-facing tool result."""
    return {
        "id": view.get("id"),
        "azimuth_deg": view.get("azimuth_deg"),
        "elevation_deg": view.get("elevation_deg"),
        "radius_factor": view.get("radius_factor"),
        "geometry_visibility": view.get("geometry_visibility"),
        "target_visible": view.get("target_visible"),
        "visible_basis": view.get("visible_basis"),
        "note": view.get("note"),
        "image": (view.get("images") or {}).get("rgb"),
    }
