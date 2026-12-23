"""gsplat renderer wrapper.

Gaussians stay in the reconstruction frame; only cameras are transformed.
The renderer's public API works entirely in the canonical frame.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..scene.frame import Frame
from ..scene.ply import GaussianCloud, SH_DEGREE
from .camera import intrinsics


class Renderer:
    def __init__(self, cloud: GaussianCloud, frame: Frame | None,
                 cfg: dict[str, Any]):
        import torch
        from gsplat import rasterization  # noqa: F401  (fail early if missing)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for rendering")
        self.torch = torch
        self._rasterization = rasterization
        self.frame = frame
        self.device = cfg.get("device", "cuda")
        self.batch_size = int(cfg.get("batch_size", 6))
        self.near_h = float(cfg.get("near_h", 0.01))
        self.far_h = float(cfg.get("far_h", 100.0))
        self.alpha_threshold = float(cfg.get("alpha_threshold", 0.05))
        self.sh = cloud.sh
        self.sh_degree = int(round(math.sqrt(self.sh.shape[1]))) - 1
        if self.sh_degree < 0:
            self.sh_degree = 0

        def t(a):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32,
                                   device=self.device)

        self.means = t(cloud.means)
        self.means_np = np.asarray(cloud.means, dtype=np.float32)
        self.quats = t(cloud.quats)
        self.scales = t(cloud.scales)
        self.opacities = t(cloud.opacities)
        self.colors = t(cloud.sh)
        self.n = int(cloud.means.shape[0])

    def _viewmats(self, poses_canon: np.ndarray, frame: Frame) -> np.ndarray:
        viewmats = []
        for pose in np.asarray(poses_canon, dtype=np.float64):
            pose_recon = frame.pose_canon_to_recon(pose)
            viewmats.append(np.linalg.inv(pose_recon))
        return np.stack(viewmats)

    def render(self, poses_canon: np.ndarray, width: int, height: int,
               fov_deg: float,
               frame_override: Frame | None = None) -> dict[str, np.ndarray]:
        """Render a batch of canonical camera-to-world poses.

        Returns RGB (M,H,W,3), depth (M,H,W) in canonical units (NaN where
        alpha is below threshold), and alpha (M,H,W).
        """
        torch = self.torch
        frame = frame_override if frame_override is not None else self.frame
        if frame is None:
            raise RuntimeError("Renderer has no frame; pass frame_override")
        poses = np.asarray(poses_canon, dtype=np.float64)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"expected (M,4,4) poses, got {poses.shape}")
        m = poses.shape[0]
        K = intrinsics(fov_deg, width, height)
        Ks_all = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        rgb_out = np.empty((m, height, width, 3), dtype=np.float32)
        depth_out = np.empty((m, height, width), dtype=np.float32)
        alpha_out = np.empty((m, height, width), dtype=np.float32)
        near = self.near_h * frame.H
        far = self.far_h * frame.H

        with torch.inference_mode():
            for start in range(0, m, self.batch_size):
                stop = min(start + self.batch_size, m)
                viewmats = self._viewmats(poses[start:stop], frame)
                viewmats_t = torch.as_tensor(viewmats, dtype=torch.float32,
                                             device=self.device)
                Ks = Ks_all[None].repeat(stop - start, 1, 1)
                rgbd, alpha, _ = self._rasterization(
                    self.means, self.quats, self.scales, self.opacities,
                    self.colors, viewmats_t, Ks, width, height,
                    sh_degree=self.sh_degree, render_mode="RGB+ED",
                    near_plane=near, far_plane=far,
                )
                rgb = rgbd[..., :3].clamp(0.0, 1.0).cpu().numpy()
                depth = frame.depth_recon_to_canon(rgbd[..., 3].cpu().numpy())
                alpha_np = alpha[..., 0].cpu().numpy()
                depth = np.where(alpha_np >= self.alpha_threshold, depth, np.nan)
                rgb_out[start:stop] = rgb
                depth_out[start:stop] = depth.astype(np.float32)
                alpha_out[start:stop] = alpha_np.astype(np.float32)
        return {"rgb": rgb_out, "depth": depth_out, "alpha": alpha_out}

    # ---- feature rendering (depth_layers / baseline) -------------------
    def _camera_depths_canon(self, pose_canon: np.ndarray, frame: Frame,
                             means_recon: np.ndarray | None = None
                             ) -> np.ndarray:
        """Centre depth of each Gaussian along the camera axis, in H units."""
        pose_recon = frame.pose_canon_to_recon(pose_canon)
        vmat = np.linalg.inv(pose_recon)
        means = self.means_np if means_recon is None else means_recon
        z = means @ vmat[2, :3] + vmat[2, 3]
        return np.asarray(z, dtype=np.float32) / float(frame.H)

    def camera_depths_canon(self, pose_canon: np.ndarray,
                            frame_override: Frame | None = None
                            ) -> np.ndarray:
        frame = frame_override if frame_override is not None else self.frame
        if frame is None:
            raise RuntimeError("Renderer has no frame")
        return self._camera_depths_canon(pose_canon, frame)

    def render_feature_moments(self, pose_canon: np.ndarray, width: int,
                               height: int, fov_deg: float | None = None,
                               *, K: np.ndarray | None = None,
                               frame_override: Frame | None = None
                               ) -> dict[str, np.ndarray]:
        """Render ``E[z]`` and ``E[z^2]`` with ``(z, z^2, 0)`` features.

        ``z`` is the camera-space centre depth in canonical (H) units.  The
        returned moments are normalised by alpha; pixels with alpha below
        ``alpha_threshold`` are NaN in the moment fields.
        """
        torch = self.torch
        frame = frame_override if frame_override is not None else self.frame
        if frame is None:
            raise RuntimeError("Renderer has no frame; pass frame_override")
        pose = np.asarray(pose_canon, dtype=np.float64).reshape(1, 4, 4)
        if K is None:
            if fov_deg is None:
                raise ValueError("render_feature_moments needs fov_deg or K")
            K = intrinsics(fov_deg, width, height)
        z = self._camera_depths_canon(pose[0], frame)
        features = np.stack([z, z * z, np.zeros_like(z)], axis=1)
        colors = torch.as_tensor(features, dtype=torch.float32,
                                 device=self.device)
        viewmats_t = torch.as_tensor(self._viewmats(pose, frame),
                                     dtype=torch.float32, device=self.device)
        Ks = torch.as_tensor(np.asarray(K, dtype=np.float32)[None],
                             dtype=torch.float32, device=self.device)
        near = self.near_h * frame.H
        far = self.far_h * frame.H
        with torch.inference_mode():
            rgbd, alpha, _ = self._rasterization(
                self.means, self.quats, self.scales, self.opacities,
                colors, viewmats_t, Ks, width, height,
                sh_degree=None, render_mode="RGB+ED",
                near_plane=near, far_plane=far,
            )
        feat = rgbd[0, ..., :3].cpu().numpy().astype(np.float64)
        alpha_np = alpha[0, ..., 0].cpu().numpy().astype(np.float64)
        safe = np.maximum(alpha_np, 1e-8)
        e_z = feat[..., 0] / safe
        e_z2 = feat[..., 1] / safe
        variance = np.maximum(e_z2 - e_z * e_z, 0.0)
        spread = np.sqrt(variance)
        relative = spread / np.maximum(np.abs(e_z), 1e-8)
        valid = alpha_np >= self.alpha_threshold
        return {
            "expected_depth": np.where(valid, e_z, np.nan).astype(np.float32),
            "second_moment": np.where(valid, e_z2, np.nan).astype(np.float32),
            "spread": np.where(valid, spread, np.nan).astype(np.float32),
            "relative_spread": np.where(valid, relative, np.nan).astype(np.float32),
            "alpha": alpha_np.astype(np.float32),
        }

    def render_alpha(self, pose_canon: np.ndarray, width: int, height: int,
                     *, K: np.ndarray, frame_override: Frame | None = None,
                     indices: np.ndarray | None = None) -> np.ndarray:
        """Render only the alpha channel, optionally for a Gaussian subset.

        ``indices`` is a boolean mask over the scene's Gaussian array.  Used by
        ``depth_layers`` to composite slab alphas; colours are irrelevant.
        """
        torch = self.torch
        frame = frame_override if frame_override is not None else self.frame
        if frame is None:
            raise RuntimeError("Renderer has no frame; pass frame_override")
        pose = np.asarray(pose_canon, dtype=np.float64).reshape(1, 4, 4)
        viewmats_t = torch.as_tensor(self._viewmats(pose, frame),
                                     dtype=torch.float32, device=self.device)
        Ks = torch.as_tensor(np.asarray(K, dtype=np.float32)[None],
                             dtype=torch.float32, device=self.device)
        near = self.near_h * frame.H
        far = self.far_h * frame.H

        def pick(array):
            if indices is None:
                return array
            return array[torch.as_tensor(indices, dtype=torch.bool,
                                         device=self.device)]

        colors = torch.zeros((int(self.n) if indices is None
                              else int(np.count_nonzero(indices)), 3),
                             dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            _rgbd, alpha, _ = self._rasterization(
                pick(self.means), pick(self.quats), pick(self.scales),
                pick(self.opacities), colors, viewmats_t, Ks, width, height,
                sh_degree=None, render_mode="RGB+ED",
                near_plane=near, far_plane=far,
            )
        return alpha[0, ..., 0].cpu().numpy().astype(np.float32)

