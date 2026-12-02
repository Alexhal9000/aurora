"""Self-test for FireANTs' fused CUDA kernels (the ``fireants_fused_ops`` package).

Why this module exists
----------------------
``fireants_fused_ops`` is a compiled CUDA extension. A build only runs on the
GPU generations it was compiled for (plus newer ones through PTX), and only
with the exact PyTorch version and CUDA major version it was built against.
A wrong build can fail in two ways:

  * at import (wrong PyTorch ABI: "undefined symbol"), which FireANTs already
    handles by falling back to its plain PyTorch code; or
  * only when a kernel launches ("no kernel image is available for execution
    on the device"), which FireANTs does NOT handle: the import works, so it
    keeps calling the fused kernels and the registration fails mid-run.

Having the package importable also changes more than the "fusedcc" loss. In
FireANTs 1.5.0 the import alone switches grid sampling and warp composition
(``fireants.interpolator``), the Adam update (``optimizers/adam.py``) and the
FFT Gaussian blur / downsampling (``utils/imageutils.py``) to the fused
kernels, for GPU Rigid as well as GPU Elastic.

So Aurora never trusts the import alone. Before the first FireANTs import in a
process, ``block_fused_ops_import()`` runs ``run_self_test()`` in a child
process (a bad kernel can poison the CUDA context, so never in the engine
itself). The test compares the fused kernels with FireANTs' plain PyTorch
versions on a small random volume. When it fails, ``sys.modules`` is set so
that every later ``import fireants_fused_ops`` raises ImportError, and FireANTs
falls back to plain PyTorch everywhere.

The installers (deployment/shared/install_fused_ops.py) run this file as a
script right after installing a prebuilt wheel and uninstall the wheel again
when the test fails, so a broken build is normally never left installed.

Command line (exit code 0 = usable)::

    python -I fusedOpsCheck.py            human-readable summary
    python -I fusedOpsCheck.py --json     one JSON line (used by Aurora)
    python -m pipeline.fusedOpsCheck      same, from AuroraClient/

Only the standard library, torch and fireants are imported, so the installers
can run this file directly, without Django or the rest of the pipeline.

Setting the environment variable ``AURORA_FUSED_OPS=0`` turns the fused
kernels off on a machine even when they pass the test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

# Environment switch: "0" / "false" / "off" turns the fused kernels off.
ENV_SWITCH = "AURORA_FUSED_OPS"

# Prefix of the JSON result line printed by ``--json``. FireANTs prints its own
# lines to stdout on import, so the parent looks for this marker.
RESULT_MARKER = "AURORA_FUSED_OPS_STATUS "

# Exit codes of the command line (read by install_fused_ops.py).
EXIT_OK = 0
EXIT_FAILED = 1          # installed but a kernel failed or gave wrong numbers
EXIT_NOT_INSTALLED = 3   # fireants_fused_ops does not import
EXIT_NO_CUDA = 4         # no CUDA GPU in this PyTorch build / machine

# Child-process time limit. Importing torch + fireants and compiling PTX for a
# GPU newer than the build (first launch only) can take a while.
SELF_TEST_TIMEOUT_S = 300

# Tolerances. Both comparisons run in float32 on a small random volume.
# Forward CC: the fused kernel is a different LNCC implementation (its own
# windowing/smoothing), so its value is close to, not equal to, the plain one:
# 0.29 % apart on a correct sm_120 build (2026-11-27). A loose check catches
# garbage (wrong arch silently returning zeros, NaN); exactness is checked by
# the determinism test and the grid sampler below.
CC_VALUE_RTOL = 0.03
# Two identical fused CC forward passes must agree to float32 round-off.
CC_REPEAT_RTOL = 1e-5
# CC gradient, two modes of the fused loss:
#  * use_ants_gradient=False (exact gradient of the fused CC): its direction is
#    compared with autograd of the plain CC (cosine similarity; the scale
#    differs). Not exactly 1 because the two CC values differ slightly.
#  * use_ants_gradient=True (FireANTs' default, what Aurora's registrations
#    use): an ANTs-style approximate gradient, legitimately ~0.77 cosine from
#    the exact one on a correct build (2026-11-27). Checked by a descent test:
#    a small step along -gradient must lower the fused loss.
CC_GRAD_MIN_COSINE = 0.95
# Largest voxel change of the descent step (images are in [1, 2]).
CC_DESCENT_STEP = 1e-3
# Grid sampling of an image with values in [0, 1].
SAMPLER_ATOL = 1e-4

_status_cache: dict = {}
_cache_lock = threading.Lock()


def _result(available: bool, reason: str, **extra) -> dict:
    """Status dict with every key present (the UI reads them without checks)."""
    status = {
        "available": available,
        "reason": reason,
        "version": None,      # fireants_fused_ops package version
        "arch": None,         # GPU compute capability, e.g. "sm_120"
        "gpu": None,          # GPU name
        "torch": None,        # torch.__version__
        "torch_cuda": None,   # torch.version.cuda, e.g. "13.0"
    }
    status.update(extra)
    return status


def _switched_off() -> bool:
    return os.environ.get(ENV_SWITCH, "").strip().lower() in ("0", "false", "off", "no")


def _device_index(device) -> int:
    """CUDA device index from None / int / "cuda:1" / torch.device."""
    if device is None:
        return 0
    if isinstance(device, int):
        return device
    index = getattr(device, "index", None)
    if index is not None:
        return int(index)
    text = str(device)
    if ":" in text:
        try:
            return int(text.rsplit(":", 1)[1])
        except ValueError:
            return 0
    return 0


# ---------------------------------------------------------------------------
# The test itself (runs in the child process)
# ---------------------------------------------------------------------------

def run_self_test(device_index: int = 0) -> dict:
    """Run the fused kernels against FireANTs' plain PyTorch versions.

    Runs in THIS process: call it only from a throwaway process (the command
    line below, or ``fused_ops_status``, which starts one).
    """
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - any import failure means "no torch"
        return _result(False, f"PyTorch does not import: {exc}")

    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if not torch.version.cuda or not torch.cuda.is_available():
        return _result(False, "no CUDA GPU available to PyTorch", **info)
    if device_index >= torch.cuda.device_count():
        device_index = 0
    major, minor = torch.cuda.get_device_capability(device_index)
    info["arch"] = f"sm_{major}{minor}"
    info["gpu"] = torch.cuda.get_device_name(device_index)

    try:
        import fireants_fused_ops  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - ImportError / OSError (ABI mismatch)
        return _result(False, f"fireants_fused_ops is not installed or does not load: {exc}", **info)
    try:
        from importlib.metadata import version as _dist_version
        info["version"] = _dist_version("fireants_fused_ops")
    except Exception:  # noqa: BLE001
        info["version"] = "unknown"

    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    generator = torch.Generator(device="cpu").manual_seed(4531)
    try:
        # 1. Local normalized cross-correlation ("fusedcc"), forward + backward.
        from fireants.losses.cc import LocalNormalizedCrossCorrelationLoss
        from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss

        n = 32
        fixed = (torch.rand(1, 1, n, n, n, generator=generator) + 1.0).to(device)
        moving_cpu = torch.rand(1, 1, n, n, n, generator=generator) + 1.0
        kwargs = dict(kernel_size=5, reduction="mean", smooth_dr=1e-3)
        fused_loss = FusedLocalNormalizedCrossCorrelationLoss(3, **kwargs).to(device)
        fused_exact = FusedLocalNormalizedCrossCorrelationLoss(
            3, use_ants_gradient=False, **kwargs).to(device)
        plain_loss = LocalNormalizedCrossCorrelationLoss(3, **kwargs).to(device)

        moving_fused = moving_cpu.clone().to(device).requires_grad_(True)
        value_fused = fused_loss(fixed, moving_fused)
        value_fused.backward()
        moving_plain = moving_cpu.clone().to(device).requires_grad_(True)
        value_plain = plain_loss(fixed, moving_plain)
        value_plain.backward()
        torch.cuda.synchronize(device)

        vf, vp = float(value_fused.detach()), float(value_plain.detach())
        if not abs(vf - vp) <= CC_VALUE_RTOL * max(abs(vp), 1e-6):
            return _result(False, f"fused CC value {vf:.6g} differs from plain CC {vp:.6g} "
                                  f"by more than {CC_VALUE_RTOL:.0%}", **info)
        with torch.no_grad():
            repeat = float(fused_loss(fixed, moving_cpu.clone().to(device)))
        torch.cuda.synchronize(device)
        if not abs(repeat - vf) <= CC_REPEAT_RTOL * max(abs(vf), 1e-6):
            return _result(False, f"fused CC is not repeatable ({vf:.8g} then {repeat:.8g})", **info)
        g_ants = moving_fused.grad
        if not bool(torch.isfinite(g_ants).all()):
            return _result(False, "fused CC (ANTs gradient) contains NaN/Inf", **info)
        # Default mode: descent test on the fused loss itself.
        step = CC_DESCENT_STEP / max(float(g_ants.abs().max()), 1e-30)
        with torch.no_grad():
            stepped = float(fused_loss(fixed, moving_fused.detach() - step * g_ants))
        torch.cuda.synchronize(device)
        if not stepped < vf:
            return _result(False, f"fused CC (ANTs gradient) is not a descent direction "
                                  f"({vf:.8g} -> {stepped:.8g})", **info)
        # Exact mode: direction against autograd of the plain CC.
        moving_exact = moving_cpu.clone().to(device).requires_grad_(True)
        fused_exact(fixed, moving_exact).backward()
        torch.cuda.synchronize(device)
        g_exact = moving_exact.grad.flatten().double()
        if not bool(torch.isfinite(g_exact).all()):
            return _result(False, "fused CC (exact gradient) contains NaN/Inf", **info)
        g_plain = moving_plain.grad.flatten().double()
        cosine = float(torch.nn.functional.cosine_similarity(g_exact, g_plain, dim=0))
        if cosine < CC_GRAD_MIN_COSINE:
            return _result(False, f"fused CC exact gradient direction differs from plain CC "
                                  f"(cosine {cosine:.4f})", **info)

        # 2. Grid sampling with a displacement field (used by every FireANTs
        #    registration once the package imports).
        from fireants.interpolator.fused_grid_sample import fused_grid_sampler_3d
        from fireants.interpolator.grid_sample import torch_grid_sampler_3d

        image = torch.rand(1, 1, 20, 22, 24, generator=generator).to(device)
        displacement = (0.05 * torch.randn(1, 20, 22, 24, 3, generator=generator)).to(device)
        sampled_fused = fused_grid_sampler_3d(image, grid=displacement, is_displacement=True,
                                              align_corners=True)
        sampled_plain = torch_grid_sampler_3d(image, grid=displacement, is_displacement=True,
                                              align_corners=True)
        torch.cuda.synchronize(device)
        diff = float((sampled_fused - sampled_plain).abs().max())
        if not diff <= SAMPLER_ATOL:
            return _result(False, f"fused grid sampler differs from PyTorch by {diff:.3g}", **info)
    except Exception as exc:  # noqa: BLE001 - "no kernel image", illegal address, ...
        text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        return _result(False, f"fused kernel failed on this GPU: {text}", **info)

    return _result(True, "fused kernels passed the self-test", **info)


# ---------------------------------------------------------------------------
# Aurora side (runs in the engine)
# ---------------------------------------------------------------------------

def _run_child(device_index: int) -> dict:
    """Run this file with ``--json`` in a fresh interpreter and parse its line."""
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "--json", "--device", str(device_index)]
    env = dict(os.environ)
    env.pop(ENV_SWITCH, None)
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                              timeout=SELF_TEST_TIMEOUT_S, **kwargs)
    except subprocess.TimeoutExpired:
        return _result(False, f"self-test did not finish within {SELF_TEST_TIMEOUT_S} s")
    except OSError as exc:
        return _result(False, f"self-test could not start: {exc}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                return json.loads(line[len(RESULT_MARKER):])
            except ValueError:
                break
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
    return _result(False, f"self-test crashed (exit {proc.returncode}): {tail[0][:300]}")


def fused_ops_status(device=None, refresh: bool = False) -> dict:
    """Whether FireANTs' fused kernels can be used on ``device`` (cached).

    Returns ``{available, reason, version, arch, gpu, torch, torch_cuda}``.
    The first call per device starts a child process (a few seconds); later
    calls return the cached answer. Never raises.
    """
    if _switched_off():
        return _result(False, f"turned off by {ENV_SWITCH}=0")
    index = _device_index(device)
    with _cache_lock:
        if not refresh and index in _status_cache:
            return dict(_status_cache[index])
        if "fireants_fused_ops" in sys.modules:
            # Imported, or blocked (None) by block_fused_ops_import(); the
            # child process is not affected by either, so test again there.
            installed = True
        else:
            try:
                import importlib.util
                installed = importlib.util.find_spec("fireants_fused_ops") is not None
            except (ImportError, ValueError):
                installed = False
        status = _run_child(index) if installed else _result(
            False, "fireants_fused_ops is not installed")
        _status_cache[index] = status
        return dict(status)


def block_fused_ops_import(device=None) -> dict:
    """Make ``import fireants_fused_ops`` fail in this process unless it passed the test.

    Call before the first ``import fireants`` in the process: FireANTs binds the
    fused kernels at import time. Returns the status dict, plus ``blocked``
    (True when FireANTs will use plain PyTorch only) and, when FireANTs was
    already imported with the kernels, ``too_late``.
    """
    status = fused_ops_status(device)
    if status["available"]:
        return {**status, "blocked": False}
    already = sys.modules.get("fireants_fused_ops")
    if already is not None:
        # Imported before this call: FireANTs has already bound the kernels.
        return {**status, "blocked": False, "too_late": True}
    sys.modules["fireants_fused_ops"] = None   # every later import raises ImportError
    os.environ["USE_FFO"] = "False"            # fireants.interpolator switch (children too)
    return {**status, "blocked": True}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _exit_code(status: dict) -> int:
    if status["available"]:
        return EXIT_OK
    reason = status["reason"]
    if "not installed" in reason or "does not load" in reason:
        return EXIT_NOT_INSTALLED
    if "no CUDA GPU" in reason or "PyTorch does not import" in reason:
        return EXIT_NO_CUDA
    return EXIT_FAILED


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Self-test FireANTs' fused CUDA kernels.")
    parser.add_argument("--json", action="store_true", help="print one machine-readable line")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = parser.parse_args(argv)

    os.environ["USE_FFO"] = "True"   # the test calls the fused functions directly anyway
    status = run_self_test(args.device)
    if args.json:
        print(RESULT_MARKER + json.dumps(status), flush=True)
    else:
        verdict = "USABLE" if status["available"] else "NOT USABLE"
        print(f"fireants_fused_ops: {verdict} - {status['reason']}")
        for key in ("version", "gpu", "arch", "torch", "torch_cuda"):
            print(f"  {key}: {status[key]}")
    return _exit_code(status)


if __name__ == "__main__":
    sys.exit(main())
