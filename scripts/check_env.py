"""Check that PyTorch can use the GPU and that gsplat can render on it.

Run inside the conda environment, from the project root:

    python scripts/check_env.py
"""

import sys


def main():
    import torch

    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False (CPU-only build, or driver problem)")
        return 1

    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {torch.cuda.get_device_name(0)} | {arch} | {mem:.1f} GiB")

    archs = torch.cuda.get_arch_list()
    print(f"architectures in this PyTorch build: {' '.join(archs)}")
    if arch not in archs:
        # A cubin also runs on a higher minor revision of the same major GPU
        # (e.g. sm_86 binaries run on sm_89, as with the RTX 4080/4090), so the
        # arch list alone is not conclusive. The GPU operation below is.
        def _sm_version(name):
            if not name.startswith("sm_"):
                return None
            try:
                return divmod(int(name[3:]), 10)
            except ValueError:
                return None

        compatible = any(
            v is not None and v[0] == major and v[1] <= minor for v in map(_sm_version, archs)
        )
        if not compatible:
            print(f"FAIL: this PyTorch build has no kernels for {arch}; install a cu128 (or newer) build")
            return 1
        print(f"NOTE: {arch} not listed, but a binary compatible with sm_{major}.x exists; verifying with real GPU ops")

    x = torch.randn(1024, 1024, device="cuda")
    (x @ x).sum().item()
    print("OK: tensor operation on the GPU")

    try:
        import gsplat
        from gsplat import rasterization
    except Exception as e:  # compile or import problems all surface here
        print(f"FAIL: cannot import gsplat: {e!r}")
        return 1
    print(f"gsplat {gsplat.__version__}")

    # A small random scene in front of a camera at the origin looking along +z.
    torch.manual_seed(0)
    n = 2000
    means = torch.randn(n, 3, device="cuda")
    means[:, 2] += 6.0
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
    scales = torch.rand(n, 3, device="cuda") * 0.15 + 0.02
    opacities = torch.rand(n, device="cuda")
    colors = torch.rand(n, 3, device="cuda")
    viewmats = torch.eye(4, device="cuda")[None]
    Ks = torch.tensor([[300.0, 0.0, 128.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]], device="cuda")[None]

    try:
        render, alpha, _ = rasterization(
            means, quats, scales, opacities, colors, viewmats, Ks, 256, 256, render_mode="RGB+ED"
        )
    except Exception as e:
        print(f"FAIL: gsplat rasterization raised: {e!r}")
        return 1

    if tuple(render.shape) != (1, 256, 256, 4) or tuple(alpha.shape) != (1, 256, 256, 1):
        print(f"FAIL: unexpected output shapes {tuple(render.shape)} {tuple(alpha.shape)}")
        return 1
    if not torch.isfinite(render).all() or alpha.mean().item() <= 0:
        print("FAIL: render is empty or contains non-finite values")
        return 1

    print(f"OK: gsplat rendered RGB + depth + alpha (mean alpha {alpha.mean().item():.2f})")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
