"""Automatic pre-startup and on-demand CUDA kernel builder for Wan 2.2 optimizations.

Compiles the pure-CUDA C ABI shared libraries under
``custom_nodes/wan_animate_prep/csrc/`` into ``.../csrc/build/``:
  - ``wan_sparse_attn`` (Block-Sparse INT8 3D Self-Attention, SM89+)
  - ``wan_vae_ops``     (Fused WanVAE RMSNorm+SiLU+CausalPad3d / Upsample, SM80+)
  - ``wan_fused_ops``   (Fused DiT AdaLN+ConvRot256 & QKV PreQuant, SM80+)

Designed to run before ComfyUI starts serving requests (and lazily if imported
standalone), with SHA-256 + target-arch stamp caching so warm startups take
< 1 ms, parallel builds on cold environments, and clean no-crash fallback when
no CUDA toolkit / host compiler is installed.

Controls:
  - ``COMFY_WAN_AUTO_BUILD=0`` : disable automatic compilation on startup/load
  - ``COMFY_WAN_CUDA_ARCH=sm_89`` : override detected GPU architecture (useful for Docker/CI)
  - ``VCVARS64`` / ``CUDA_PATH`` / ``CUDA_HOME`` : optional toolchain overrides

CLI usage (e.g. Dockerfile / pre-start script):
    python -m comfy.wan_kernel_build [--arch sm_89] [--force] [--only wan_vae_ops ...]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_CSRC_DIR = os.path.join(_REPO, "custom_nodes", "wan_animate_prep", "csrc")
_BUILD_DIR = os.path.join(_CSRC_DIR, "build")

_IS_WINDOWS = sys.platform == "win32"
_LIB_EXT = ".dll" if _IS_WINDOWS else ".so"


@dataclass(frozen=True)
class KernelSpec:
    name: str
    source_file: str
    opt_out_env: str
    min_cc: tuple[int, int]
    win_flags: tuple[str, ...]
    linux_flags: tuple[str, ...]


KERNEL_SPECS: dict[str, KernelSpec] = {
    "wan_sparse_attn": KernelSpec(
        name="wan_sparse_attn",
        source_file="wan_sparse_attn.cu",
        opt_out_env="COMFY_WAN_ANIMATE_SPARSE_ATTN",
        min_cc=(8, 9),
        win_flags=("-diag-suppress", "2464", "-cudart", "static", "-Xcompiler", "/Zc:preprocessor,/wd4819"),
        linux_flags=("-diag-suppress", "2464", "-Xcompiler", "-O3,-fPIC"),
    ),
    "wan_vae_ops": KernelSpec(
        name="wan_vae_ops",
        source_file="wan_vae_ops.cu",
        opt_out_env="COMFY_WAN_VAE_FUSED",
        min_cc=(8, 0),
        win_flags=("-Xcompiler", "/O2,/MD,/wd4819"),
        linux_flags=("-Xcompiler", "-O3,-fPIC"),
    ),
    "wan_fused_ops": KernelSpec(
        name="wan_fused_ops",
        source_file="wan_fused_ops.cu",
        opt_out_env="COMFY_WAN_DIT_FUSED",
        min_cc=(8, 0),
        win_flags=("-Xcompiler", "/O2,/MD,/wd4819"),
        linux_flags=("-Xcompiler", "-O3,-fPIC"),
    ),
}

_LOCKS: dict[str, threading.Lock] = {name: threading.Lock() for name in KERNEL_SPECS}
_TOOLCHAIN_LOCK = threading.Lock()
_CACHED_MSVC_ENV: dict[str, str] | None = None
_CACHED_MSVC_PROBED = False
_CACHED_NVCC: str | None = None
_CACHED_NVCC_PROBED = False
_CACHED_NVCC_VER: str | None = None


def auto_build_enabled() -> bool:
    """Return True unless COMFY_WAN_AUTO_BUILD=0."""
    return os.environ.get("COMFY_WAN_AUTO_BUILD", "1") != "0"


def kernel_source_path(name: str, csrc_dir: str | None = None) -> str:
    spec = KERNEL_SPECS[name]
    return os.path.join(csrc_dir or _CSRC_DIR, spec.source_file)


def kernel_binary_path(name: str, build_dir: str | None = None) -> str:
    return os.path.join(build_dir or _BUILD_DIR, f"{name}{_LIB_EXT}")


def _stamp_path(name: str, build_dir: str | None = None) -> str:
    return os.path.join(build_dir or _BUILD_DIR, f"{name}.stamp")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_cuda_arch(raw: str) -> tuple[str, tuple[int, int]] | None:
    """Normalize 'sm_89', '89', or '8.9' into ('sm_89', (8, 9))."""
    s = raw.strip().lower()
    if not s:
        return None
    m = re.fullmatch(r"(?:sm_|compute_)?(\d+)\.(\d+)", s)
    if m:
        maj, minor = int(m.group(1)), int(m.group(2))
        return f"sm_{maj}{minor}", (maj, minor)
    m = re.fullmatch(r"(?:sm_|compute_)?(\d+)(\d)", s)
    if m:
        maj, minor = int(m.group(1)), int(m.group(2))
        return f"sm_{maj}{minor}", (maj, minor)
    return None


def detect_cuda_arch(arch_override: str | None = None) -> tuple[str, tuple[int, int]] | None:
    """Detect target CUDA SM architecture via override, torch, or nvidia-smi."""
    raw = arch_override or os.environ.get("COMFY_WAN_CUDA_ARCH", "")
    if raw:
        parsed = parse_cuda_arch(raw)
        if parsed is None:
            logging.warning("[wan_kernel_build] invalid COMFY_WAN_CUDA_ARCH=%r", raw)
        return parsed

    try:
        import torch

        if getattr(torch.version, "hip", None) is not None:
            return None
        if not torch.cuda.is_available():
            return None
        maj, minor = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{minor}", (int(maj), int(minor))
    except Exception:
        pass

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            first = out.strip().splitlines()[0] if out.strip() else ""
            return parse_cuda_arch(first)
        except Exception:
            return None
    return None


def _parse_cuda_version_dir(name: str) -> tuple[int, ...]:
    m = re.match(r"v?(\d+(?:\.\d+)*)", name)
    if not m:
        return (0,)
    return tuple(int(p) for p in m.group(1).split("."))


def find_nvcc() -> str | None:
    """Locate nvcc from CUDA_PATH/CUDA_HOME, PATH, or standard install roots."""
    global _CACHED_NVCC, _CACHED_NVCC_PROBED
    if _CACHED_NVCC_PROBED:
        return _CACHED_NVCC

    exe = "nvcc.exe" if _IS_WINDOWS else "nvcc"
    candidates: list[str] = []
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_var, "")
        if root:
            candidates.append(os.path.join(root, "bin", exe))

    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        candidates.append(which_nvcc)

    if _IS_WINDOWS:
        toolkit_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
        if os.path.isdir(toolkit_root):
            try:
                subdirs = sorted(
                    os.listdir(toolkit_root),
                    key=_parse_cuda_version_dir,
                    reverse=True,
                )
            except OSError:
                subdirs = []
            for sub in subdirs:
                candidates.append(os.path.join(toolkit_root, sub, "bin", exe))
    else:
        candidates.extend(["/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"])

    found = next((p for p in candidates if p and os.path.isfile(p)), None)
    _CACHED_NVCC = found
    _CACHED_NVCC_PROBED = True
    return found


def cuda_runtime_dirs() -> list[str]:
    """Return candidate CUDA runtime DLL directories (torch/lib, CUDA_PATH/bin, nvcc dir)."""
    dirs: list[str] = []
    try:
        import torch

        dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except Exception:
        pass
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_var, "")
        if root:
            dirs.append(os.path.join(root, "bin"))
    nvcc = find_nvcc()
    if nvcc:
        dirs.append(os.path.dirname(os.path.abspath(nvcc)))
    seen: set[str] = set()
    unique: list[str] = []
    for d in dirs:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            unique.append(d)
    return unique


def _nvcc_version(nvcc: str) -> str:
    global _CACHED_NVCC_VER
    if _CACHED_NVCC_VER is not None:
        return _CACHED_NVCC_VER
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10)
        for line in out.splitlines():
            if "release" in line.lower():
                _CACHED_NVCC_VER = line.strip()
                return _CACHED_NVCC_VER
        _CACHED_NVCC_VER = out.strip().splitlines()[-1] if out.strip() else "unknown"
    except Exception:
        _CACHED_NVCC_VER = "unknown"
    return _CACHED_NVCC_VER


def _find_vcvars64() -> str | None:
    if not _IS_WINDOWS:
        return None
    candidates: list[str] = []
    env_vc = os.environ.get("VCVARS64", "")
    if env_vc:
        candidates.append(env_vc)
    vs_install = os.environ.get("VSINSTALLDIR", "")
    if vs_install:
        candidates.append(os.path.join(vs_install, "VC", "Auxiliary", "Build", "vcvars64.bat"))

    # Prefer portable D:\dev\install\vs before system-wide vswhere entries
    candidates.append(r"D:\dev\install\vs\VC\Auxiliary\Build\vcvars64.bat")

    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.isfile(vswhere):
        try:
            inst = subprocess.check_output(
                [
                    vswhere,
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if inst:
                candidates.append(os.path.join(inst, "VC", "Auxiliary", "Build", "vcvars64.bat"))
        except Exception:
            pass

    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    for base in (pf, pf86):
        for year in ("2022", "2019"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                candidates.append(
                    os.path.join(base, "Microsoft Visual Studio", year, edition, "VC", "Auxiliary", "Build", "vcvars64.bat")
                )

    return next((p for p in candidates if p and os.path.isfile(p)), None)


def _get_build_env(nvcc: str) -> dict[str, str] | None:
    """Return environment dict ready to run nvcc (with MSVC vars on Windows)."""
    global _CACHED_MSVC_ENV, _CACHED_MSVC_PROBED

    nvcc_bin = os.path.dirname(os.path.abspath(nvcc))
    if not _IS_WINDOWS:
        env = os.environ.copy()
        env["PATH"] = nvcc_bin + os.pathsep + env.get("PATH", "")
        return env

    with _TOOLCHAIN_LOCK:
        if _CACHED_MSVC_PROBED:
            if _CACHED_MSVC_ENV is None:
                return None
            env = _CACHED_MSVC_ENV.copy()
            env["PATH"] = nvcc_bin + os.pathsep + env.get("PATH", "")
            return env

        if shutil.which("cl.exe"):
            _CACHED_MSVC_ENV = os.environ.copy()
            _CACHED_MSVC_PROBED = True
            env = _CACHED_MSVC_ENV.copy()
            env["PATH"] = nvcc_bin + os.pathsep + env.get("PATH", "")
            return env

        vcvars = _find_vcvars64()
        if vcvars is None:
            _CACHED_MSVC_ENV = None
            _CACHED_MSVC_PROBED = True
            return None

        try:
            cmd_str = f'cmd.exe /d /s /c "call "{vcvars}" >nul 2>&1 && set"'
            proc = subprocess.run(
                cmd_str,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                logging.warning("[wan_kernel_build] vcvars64 failed (rc=%s): %s", proc.returncode, (proc.stderr or "").strip()[:300])
                _CACHED_MSVC_ENV = None
                _CACHED_MSVC_PROBED = True
                return None
            captured: dict[str, str] = {}
            for line in proc.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k:
                        captured[k] = v
            _CACHED_MSVC_ENV = captured if captured else None
        except Exception as exc:
            logging.warning("[wan_kernel_build] failed to capture vcvars64 env: %r", exc)
            _CACHED_MSVC_ENV = None
        _CACHED_MSVC_PROBED = True

        if _CACHED_MSVC_ENV is None:
            return None
        env = _CACHED_MSVC_ENV.copy()
        env["PATH"] = nvcc_bin + os.pathsep + env.get("PATH", "")
        return env


def _is_up_to_date(name: str, src_path: str, out_path: str, stamp_path: str, arch: str) -> bool:
    if not os.path.isfile(out_path):
        return False
    if os.path.isfile(stamp_path):
        try:
            with open(stamp_path, "r", encoding="utf-8") as f:
                stamp = json.load(f)
            return (
                stamp.get("sha256") == _file_sha256(src_path)
                and stamp.get("arch") == arch
                and stamp.get("platform") == sys.platform
            )
        except Exception:
            return False
    # Pre-built binary without stamp (e.g. manual build): trust if newer than source.
    try:
        return os.path.getmtime(out_path) >= os.path.getmtime(src_path)
    except OSError:
        return False


def _cleanup_temp_artifacts(tmp_out: str) -> None:
    stem, _ = os.path.splitext(tmp_out)
    for path in (tmp_out, stem + ".exp", stem + ".lib", stem + ".pdb"):
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def ensure_kernel(
    name: str,
    *,
    force: bool = False,
    arch_override: str | None = None,
    csrc_dir: str | None = None,
    build_dir: str | None = None,
    respect_auto_build_env: bool = True,
) -> str | None:
    """Ensure ``name`` is compiled for the active GPU, returning its binary path or None."""
    if name not in KERNEL_SPECS:
        raise KeyError(f"Unknown Wan kernel: {name}")
    spec = KERNEL_SPECS[name]
    src_path = kernel_source_path(name, csrc_dir)
    out_dir = build_dir or _BUILD_DIR
    out_path = kernel_binary_path(name, out_dir)
    stamp_file = _stamp_path(name, out_dir)

    if not os.path.isfile(src_path):
        return out_path if os.path.isfile(out_path) else None

    detected = detect_cuda_arch(arch_override)
    if detected is None:
        return out_path if os.path.isfile(out_path) else None
    arch, cc = detected
    if cc < spec.min_cc:
        return None

    if not force and _is_up_to_date(name, src_path, out_path, stamp_file, arch):
        return out_path

    if respect_auto_build_env and not auto_build_enabled():
        return out_path if os.path.isfile(out_path) else None

    with _LOCKS[name]:
        if not force and _is_up_to_date(name, src_path, out_path, stamp_file, arch):
            return out_path

        nvcc = find_nvcc()
        if nvcc is None:
            logging.warning(
                "[wan_kernel_build] nvcc not found; skipping auto-build of %s (using fallback).",
                name,
            )
            return out_path if os.path.isfile(out_path) else None

        build_env = _get_build_env(nvcc)
        if build_env is None:
            logging.warning(
                "[wan_kernel_build] MSVC host compiler (vcvars64.bat / cl.exe) not found; "
                "skipping auto-build of %s (using fallback).",
                name,
            )
            return out_path if os.path.isfile(out_path) else None

        os.makedirs(out_dir, exist_ok=True)
        tmp_out = os.path.join(out_dir, f"{name}.{os.getpid()}.{threading.get_ident()}.tmp{_LIB_EXT}")
        extra_flags = spec.win_flags if _IS_WINDOWS else spec.linux_flags
        cmd = [
            nvcc,
            f"-arch={arch}",
            "-O3",
            "-std=c++17",
            "--shared",
            *extra_flags,
            src_path,
            "-o",
            tmp_out,
        ]
        logging.info("[wan_kernel_build] Compiling %s for %s ...", spec.source_file, arch)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env=build_env,
                cwd=os.path.dirname(src_path),
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except Exception as exc:
            _cleanup_temp_artifacts(tmp_out)
            logging.warning("[wan_kernel_build] Failed to invoke nvcc for %s: %r", name, exc)
            return out_path if os.path.isfile(out_path) else None

        if proc.returncode != 0 or not os.path.isfile(tmp_out):
            _cleanup_temp_artifacts(tmp_out)
            tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
            logging.warning(
                "[wan_kernel_build] Build failed for %s (rc=%s): %s",
                name,
                proc.returncode,
                tail,
            )
            return out_path if os.path.isfile(out_path) else None

        try:
            os.replace(tmp_out, out_path)
        except PermissionError as exc:
            _cleanup_temp_artifacts(tmp_out)
            if os.path.isfile(out_path):
                logging.warning("[wan_kernel_build] %s is locked by another process (%r); keeping existing binary.", out_path, exc)
                return out_path
            return None
        finally:
            _cleanup_temp_artifacts(tmp_out)

        stamp = {
            "sha256": _file_sha256(src_path),
            "arch": arch,
            "nvcc": _nvcc_version(nvcc),
            "platform": sys.platform,
        }
        try:
            tmp_stamp = f"{stamp_file}.{os.getpid()}.tmp"
            with open(tmp_stamp, "w", encoding="utf-8") as f:
                json.dump(stamp, f, indent=2)
                f.write("\n")
            os.replace(tmp_stamp, stamp_file)
        except OSError:
            pass

        elapsed = time.perf_counter() - t0
        logging.info("[wan_kernel_build] Built %s (%s) in %.2fs", os.path.basename(out_path), arch, elapsed)
        return out_path


def ensure_all_kernels(
    *,
    names: list[str] | tuple[str, ...] | None = None,
    force: bool = False,
    arch_override: str | None = None,
    parallel: bool = True,
    respect_opt_out: bool = True,
    respect_auto_build_env: bool = True,
) -> dict[str, str | None]:
    """Ensure all enabled Wan 2.2 CUDA kernels are compiled before serving requests."""
    target_names = list(names) if names is not None else list(KERNEL_SPECS.keys())
    if respect_auto_build_env and not auto_build_enabled():
        return {n: (kernel_binary_path(n) if os.path.isfile(kernel_binary_path(n)) else None) for n in target_names}

    detected = detect_cuda_arch(arch_override)
    if detected is None:
        return {n: None for n in target_names}
    arch, cc = detected

    to_build: list[str] = []
    results: dict[str, str | None] = {}
    for n in target_names:
        spec = KERNEL_SPECS[n]
        if respect_opt_out and os.environ.get(spec.opt_out_env, "1") == "0":
            results[n] = None
            continue
        if cc < spec.min_cc:
            results[n] = None
            continue
        src_path = kernel_source_path(n)
        out_path = kernel_binary_path(n)
        stamp_file = _stamp_path(n)
        if not os.path.isfile(src_path):
            results[n] = out_path if os.path.isfile(out_path) else None
            continue
        if not force and _is_up_to_date(n, src_path, out_path, stamp_file, arch):
            results[n] = out_path
            continue
        to_build.append(n)

    if not to_build:
        return results

    nvcc = find_nvcc()
    if nvcc is None:
        logging.warning(
            "[wan_kernel_build] nvcc not found; skipping pre-startup build of %s (using fallback).",
            ", ".join(to_build),
        )
        for n in to_build:
            p = kernel_binary_path(n)
            results[n] = p if os.path.isfile(p) else None
        return results

    if _get_build_env(nvcc) is None:
        logging.warning(
            "[wan_kernel_build] MSVC host compiler not found; skipping pre-startup build of %s (using fallback).",
            ", ".join(to_build),
        )
        for n in to_build:
            p = kernel_binary_path(n)
            results[n] = p if os.path.isfile(p) else None
        return results

    t0 = time.perf_counter()
    logging.info(
        "[wan_kernel_build] Pre-building %d Wan 2.2 CUDA kernel(s) for %s: %s",
        len(to_build),
        arch,
        ", ".join(to_build),
    )
    if parallel and len(to_build) > 1:
        with ThreadPoolExecutor(max_workers=len(to_build)) as pool:
            fut_map = {
                pool.submit(
                    ensure_kernel,
                    n,
                    force=force,
                    arch_override=arch,
                    respect_auto_build_env=False,
                ): n
                for n in to_build
            }
            for fut in as_completed(fut_map):
                n = fut_map[fut]
                try:
                    results[n] = fut.result()
                except Exception as exc:
                    logging.warning("[wan_kernel_build] Build error for %s: %r", n, exc)
                    results[n] = None
    else:
        for n in to_build:
            results[n] = ensure_kernel(
                n,
                force=force,
                arch_override=arch,
                respect_auto_build_env=False,
            )

    built_ok = sum(1 for n in to_build if results.get(n))
    logging.info(
        "[wan_kernel_build] Pre-build complete: %d/%d ready in %.2fs",
        built_ok,
        len(to_build),
        time.perf_counter() - t0,
    )
    return results


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Wan 2.2 custom CUDA kernels.")
    parser.add_argument("--arch", default=None, help="Target CUDA arch (e.g. sm_89). Auto-detected if omitted.")
    parser.add_argument("--force", action="store_true", help="Force recompilation even if up to date.")
    parser.add_argument("--serial", action="store_true", help="Compile kernels sequentially instead of in parallel.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(KERNEL_SPECS.keys()),
        default=None,
        help="Build only the specified kernel(s).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = ensure_all_kernels(
        names=args.only,
        force=args.force,
        arch_override=args.arch,
        parallel=not args.serial,
        respect_opt_out=False,
        respect_auto_build_env=False,
    )
    targets = args.only or list(KERNEL_SPECS.keys())
    failed = [n for n in targets if not results.get(n)]
    if failed:
        logging.error("[wan_kernel_build] Failed or skipped: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
