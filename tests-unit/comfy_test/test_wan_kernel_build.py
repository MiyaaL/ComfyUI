"""Unit tests for comfy.wan_kernel_build (automatic pre-startup & on-demand CUDA builder)."""

from __future__ import annotations

import ast
import json
import os
import sys

import pytest

import comfy.wan_kernel_build as wkb


def test_parse_cuda_arch_variants():
    assert wkb.parse_cuda_arch("sm_89") == ("sm_89", (8, 9))
    assert wkb.parse_cuda_arch("89") == ("sm_89", (8, 9))
    assert wkb.parse_cuda_arch("8.9") == ("sm_89", (8, 9))
    assert wkb.parse_cuda_arch("compute_90") == ("sm_90", (9, 0))
    assert wkb.parse_cuda_arch("sm_120") == ("sm_120", (12, 0))
    assert wkb.parse_cuda_arch("12.0") == ("sm_120", (12, 0))
    assert wkb.parse_cuda_arch("") is None
    assert wkb.parse_cuda_arch("invalid") is None


def test_auto_build_opt_out_env(monkeypatch, tmp_path):
    src_dir = tmp_path / "csrc"
    bld_dir = tmp_path / "build"
    src_dir.mkdir()
    (src_dir / "wan_vae_ops.cu").write_text("// dummy\n", encoding="utf-8")

    monkeypatch.setenv("COMFY_WAN_AUTO_BUILD", "0")
    monkeypatch.setenv("COMFY_WAN_CUDA_ARCH", "sm_89")
    assert not wkb.auto_build_enabled()
    called = []
    monkeypatch.setattr(wkb, "find_nvcc", lambda: called.append(1) or "/fake/nvcc")

    res = wkb.ensure_kernel("wan_vae_ops", csrc_dir=str(src_dir), build_dir=str(bld_dir))
    assert res is None
    assert called == []


def test_stamp_freshness_and_source_change_invalidation(monkeypatch, tmp_path):
    src_dir = tmp_path / "csrc"
    bld_dir = tmp_path / "build"
    src_dir.mkdir()
    bld_dir.mkdir()

    src = src_dir / "wan_vae_ops.cu"
    src.write_text("// v1\n", encoding="utf-8")
    out = bld_dir / f"wan_vae_ops{wkb._LIB_EXT}"
    out.write_bytes(b"fake-bin")
    stamp = bld_dir / "wan_vae_ops.stamp"
    stamp.write_text(
        json.dumps(
            {
                "sha256": wkb._file_sha256(str(src)),
                "arch": "sm_89",
                "nvcc": "release 13.3",
                "platform": sys.platform,
            }
        ),
        encoding="utf-8",
    )

    assert wkb._is_up_to_date("wan_vae_ops", str(src), str(out), str(stamp), "sm_89")
    # Different target arch invalidates stamp.
    assert not wkb._is_up_to_date("wan_vae_ops", str(src), str(out), str(stamp), "sm_90")
    # Editing source invalidates stamp.
    src.write_text("// v2\n", encoding="utf-8")
    assert not wkb._is_up_to_date("wan_vae_ops", str(src), str(out), str(stamp), "sm_89")


def test_missing_nvcc_falls_back_cleanly(monkeypatch, tmp_path):
    src_dir = tmp_path / "csrc"
    bld_dir = tmp_path / "build"
    src_dir.mkdir()
    (src_dir / "wan_fused_ops.cu").write_text("// dummy\n", encoding="utf-8")

    monkeypatch.setenv("COMFY_WAN_AUTO_BUILD", "1")
    monkeypatch.setenv("COMFY_WAN_CUDA_ARCH", "sm_89")
    monkeypatch.setattr(wkb, "find_nvcc", lambda: None)

    res = wkb.ensure_kernel("wan_fused_ops", csrc_dir=str(src_dir), build_dir=str(bld_dir))
    assert res is None


def test_min_cc_filter_skips_unsupported_arch(monkeypatch, tmp_path):
    src_dir = tmp_path / "csrc"
    bld_dir = tmp_path / "build"
    src_dir.mkdir()
    (src_dir / "wan_sparse_attn.cu").write_text("// dummy\n", encoding="utf-8")

    monkeypatch.setenv("COMFY_WAN_AUTO_BUILD", "1")
    monkeypatch.setenv("COMFY_WAN_CUDA_ARCH", "sm_86")
    called = []
    monkeypatch.setattr(wkb, "find_nvcc", lambda: called.append(1) or "/fake/nvcc")

    res = wkb.ensure_kernel("wan_sparse_attn", csrc_dir=str(src_dir), build_dir=str(bld_dir))
    assert res is None
    assert called == []


@pytest.mark.skipif(wkb.find_nvcc() is None or wkb.detect_cuda_arch() is None, reason="CUDA toolkit or GPU unavailable")
def test_ensure_all_kernels_ready_and_fast_warm_check():
    res = wkb.ensure_all_kernels(parallel=True)
    assert res["wan_vae_ops"] and os.path.isfile(res["wan_vae_ops"])
    assert res["wan_fused_ops"] and os.path.isfile(res["wan_fused_ops"])
    detected = wkb.detect_cuda_arch()
    if detected and detected[1] >= (8, 9):
        assert res["wan_sparse_attn"] and os.path.isfile(res["wan_sparse_attn"])


def test_main_start_comfyui_does_not_shadow_comfy_global():
    main_py = os.path.join(os.path.dirname(os.path.dirname(wkb.__file__)), "main.py")
    with open(main_py, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=main_py)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "start_comfyui")
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Import):
            for alias in sub.names:
                bound = alias.asname or alias.name.split(".")[0]
                assert bound != "comfy", "local `import comfy.*` inside start_comfyui shadows module global `comfy`"
