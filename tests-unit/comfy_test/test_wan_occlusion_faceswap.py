"""Unit tests for Route-A facial occlusion handling (masking.py, occlusion.py, gen_faceswap.py, streaming_faceswap.py)."""

from __future__ import annotations

import json
import os
import types

import cv2
import numpy as np
import torch

import custom_nodes.wan_animate_prep.gen_faceswap as gf
import custom_nodes.wan_animate_prep.masking as msk
import custom_nodes.wan_animate_prep.occlusion as occ
import custom_nodes.wan_animate_prep.streaming_faceswap as sf


def _make_kp(x: float, y: float):
    return types.SimpleNamespace(x=x, y=y)


def test_blockify_mask_occlusion_aware_keeps_large_core_visible_and_paints_thin_finger():
    h, w = 128, 128
    face_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(face_mask, (64, 64), 48, 255, -1)

    # 1. Large occluder (palm/mic body 44x44) inside face -> core blocks must become 0 (visible in bg)
    occ_large = np.zeros((h, w), dtype=np.float32)
    occ_large[42:86, 42:86] = 1.0
    out_large = msk.blockify_mask_occlusion_aware(face_mask, occ_large, block=8, face_scale=96.0)
    assert out_large[64, 64] == 0, "Large occluder core must remain visible in background_video"
    assert out_large[24, 64] == 255, "Unoccluded forehead must stay in Stage 2 generation mask"

    # 2. Very thin finger/cable (4px wide) -> eroded away so Stage 2 paints seamless swapped skin underneath
    occ_thin = np.zeros((h, w), dtype=np.float32)
    occ_thin[32:96, 62:66] = 1.0
    out_thin = msk.blockify_mask_occlusion_aware(face_mask, occ_thin, block=8, face_scale=120.0)
    assert out_thin[64, 64] == 255, "Thin occluder should be painted underneath in Stage 2 (pasted back crisp in Stage 3)"


def test_extract_xseg_occluder_mask_catches_skin_and_nonskin_without_clean_fp():
    h, w = 256, 256
    fg_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(fg_u8, (128, 128), (56, 72), 0, 0, 360, 255, -1)
    hair_u8 = np.zeros((h, w), dtype=np.uint8)
    hull_u8 = fg_u8.copy()

    # Clean face: xmask=1 inside face, 0 outside -> zero occluders
    xmask_clean = (fg_u8 > 0).astype(np.float32)
    occ_clean = msk.extract_xseg_occluder_mask(fg_u8, hair_u8, hull_u8, xmask_clean, face_scale=120.0)
    assert float(occ_clean.max()) < 0.05

    # Skin-toned hand inside fg_u8: xmask drops to 0.05 in a central vertical strip while fg_u8 still thinks it's skin
    xmask_skin = xmask_clean.copy()
    xmask_skin[85:185, 112:144] = 0.05
    occ_skin = msk.extract_xseg_occluder_mask(fg_u8, hair_u8, hull_u8, xmask_skin, face_scale=120.0)
    assert float(occ_skin[135, 128]) >= 0.80
    assert float(occ_skin[90, 90]) < 0.05

    # Non-skin dark bar cutting face in half: BOTH fg_u8 and xmask are 0 in the strip, while hull bridges across
    fg_cut = fg_u8.copy()
    fg_cut[112:144, :] = 0
    xmask_dark = (fg_cut > 0).astype(np.float32)
    occ_dark = msk.extract_xseg_occluder_mask(fg_cut, hair_u8, hull_u8, xmask_dark, face_scale=120.0)
    assert float(occ_dark[128, 128]) >= 0.80
    assert float(occ_dark[80, 128]) < 0.05


def test_dual_layer_hd_composite_exact_occluder_preservation():
    # 128x128 HD output, 64x64 outer mask, crisp 128x128 HD occluder strip across center
    gen = torch.full((2, 128, 128, 3), 0.9, dtype=torch.float32)
    src = torch.full((2, 128, 128, 3), 0.2, dtype=torch.float32)
    outer_mask = torch.zeros((2, 64, 64), dtype=torch.float32)
    outer_mask[:, 8:56, 8:56] = 1.0

    # Frame 0 has an HD occluder bar [52:76, 30:98]; frame 1 is clean (None)
    occ0 = np.zeros((128, 128), dtype=np.uint8)
    occ0[52:76, 30:98] = 255
    occ_list: list[np.ndarray | None] = [occ0, None]

    out = gf._composite_preserve_outside_inplace(
        gen.clone(), src, outer_mask, blend_feather=24, batch_size=2, occluder_hd_list=occ_list
    )

    # Frame 0 inside occluder bar must match source EXACTLY (0.000000 diff)
    diff_occ = (out[0, 54:74, 34:94] - src[0, 54:74, 34:94]).abs().max().item()
    assert diff_occ == 0.0

    # Frame 0 immediately adjacent (4px above the occluder bar, well inside outer face) must NOT suffer a 24px ghost halo!
    val_above = out[0, 46, 64, 0].item()
    assert val_above > 0.85, f"Expected crisp non-feathered swap right next to occluder, got {val_above:.3f}"

    # Outside outer face mask must match source EXACTLY
    assert (out[:, 0:8, 0:8] - src[:, 0:8, 0:8]).abs().max().item() == 0.0

    # Frame 1 (clean, occ=None) interior must be 100% generated face
    assert abs(out[1, 64, 64, 0].item() - 0.9) < 1e-4


def test_pose_occluder_seeds_detect_hands_and_other_people():
    h, w = 200, 200
    box = np.array([60.0, 50.0, 140.0, 150.0], dtype=np.float32)
    hull = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(hull, (60, 50), (140, 150), 255, -1)

    # Primary person with hand inside face + another person whose arm enters cheek
    primary = types.SimpleNamespace(
        body=types.SimpleNamespace(keypoints=[]),
        left_hand=[_make_kp(100.0, 100.0), _make_kp(105.0, 110.0)],
        right_hand=[_make_kp(10.0, 180.0), _make_kp(15.0, 185.0)],  # far outside face
    )
    other = types.SimpleNamespace(
        body=types.SimpleNamespace(keypoints=[_make_kp(130.0, 120.0), _make_kp(190.0, 190.0)]),
        left_hand=[],
        right_hand=[],
    )
    pts, hint = occ.extract_pose_occluder_seeds([primary, other], primary, box, hull, w, h)
    assert len(pts) == 3  # 2 left_hand pts + 1 other body pt
    assert hint[100, 100] == 255
    assert hint[120, 130] == 255
    assert hint[180, 10] == 0


def test_heal_occluded_face_crops_stabilizes_only_occluded_region():
    gen_h, gen_w = 128, 128
    box = np.array([32.0, 24.0, 96.0, 104.0], dtype=np.float32)
    boxes = np.tile(box[None, :], (3, 1))
    hull = np.zeros((gen_h, gen_w), dtype=np.uint8)
    cv2.rectangle(hull, (32, 24), (96, 104), 255, -1)

    # Frame 0 clean donor (value 200), Frame 1 heavily occluded in lower half (value 10 in lower half, 180 in upper)
    clean_crop = np.full((512, 512, 3), 200, dtype=np.uint8)
    occ_crop = np.full((512, 512, 3), 180, dtype=np.uint8)
    occ_crop[280:, :] = 10

    occ_clean = np.zeros((gen_h, gen_w), dtype=np.float32)
    occ_heavy = np.zeros((gen_h, gen_w), dtype=np.float32)
    occ_heavy[68:104, 32:96] = 1.0  # >40% of hull covered

    healed, n_healed = occ.heal_occluded_face_crops(
        face_crops_u8=[clean_crop.copy(), occ_crop.copy(), clean_crop.copy()],
        smooth_boxes=boxes,
        occ_gen_list=[occ_clean, occ_heavy, occ_clean],
        face_hulls_gen=[hull, hull, hull],
        has_person=[True, True, True],
        face_crop_scale=1.35,
    )
    assert n_healed == 1
    # Clean frame 0 untouched
    assert np.array_equal(healed[0], clean_crop)
    # Upper unoccluded region of frame 1 stays close to live frame 1 (180)
    assert abs(float(healed[1][80, 256, 0]) - 180.0) < 3.0
    # Lower heavily occluded region of frame 1 healed close to brightness-matched donor (~180, NOT 10!)
    assert float(healed[1][420, 256, 0]) > 140.0


def test_bridge_occlusion_gaps():
    # Gap of 20 frames (<=36) bridged; gap of 50 frames (>36) not bridged
    valid = [0, 1, 22, 23, 75, 76]
    hp = sf._bridge_occlusion_gaps(valid, n=80, interior_max_gap=36, edge_max_gap=12)
    assert all(hp[0:24])
    assert not hp[50]
    assert hp[75] and hp[76]


def test_preprocess_streaming_segment_face_mode_no_typeerror(monkeypatch):
    """Regression test: mode='face' in _preprocess_streaming_segment must not crash with TypeError."""
    n, out_h, out_w, gen_h, gen_w = 4, 128, 128, 64, 64
    src_u8 = [np.full((out_h, out_w, 3), 128, dtype=np.uint8) for _ in range(n)]

    fake_pose = types.SimpleNamespace(
        body=types.SimpleNamespace(keypoints=[_make_kp(32.0, 28.0), _make_kp(32.0, 52.0)]),
        face=[_make_kp(24.0 + (k % 5) * 4.0, 20.0 + (k // 15) * 4.0) for k in range(68)],
        left_hand=[],
        right_hand=[],
    )
    fake_det = types.SimpleNamespace(detect_poses=lambda rgb: [fake_pose])
    fake_draw = lambda poses, h, w, **kw: np.zeros((h, w, 3), dtype=np.uint8)

    import custom_nodes.wan_animate_prep as wap

    monkeypatch.setattr(wap, "_load_dwpose", lambda device: (fake_det, fake_draw))
    monkeypatch.setattr(sf, "extract_face_box_from_pose", lambda p, w, h: (16.0, 12.0, 48.0, 48.0))
    # Disable heavy models so this runs fast and deterministic on CPU
    monkeypatch.setattr(sf, "parse_segment_faces_gpu", lambda **kw: None)
    monkeypatch.setattr(sf, "get_cached_onnx_net", lambda env, fn: None)
    monkeypatch.setattr(sf, "find_sam2_model_dir", lambda: None)

    res = sf._preprocess_streaming_segment(
        src_frames_u8=src_u8,
        gen_w=gen_w,
        gen_h=gen_h,
        mode="face",
        mask_pad=1.05,
        face_crop_scale=1.35,
        hairline_inpaint_px=16,
        target_emb=None,
        id_threshold=0.32,
        auto_lock_identity=False,
        dwpose_device=torch.device("cpu"),
        occlusion_mode="auto_sam2",
    )
    assert len(res) == 6
    pose_t, face_t, bg_t, mask_t, soft_t, occ_hd = res
    assert pose_t.shape == (n, gen_h, gen_w, 3)
    assert face_t.shape == (n, 512, 512, 3)
    assert mask_t.shape == (n, gen_h, gen_w)
    assert soft_t.shape == (n, gen_h, gen_w)
    assert len(occ_hd) == n


def test_workflow_json_node40_widget_alignment():
    repo_wf = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "workflows", "wan22-golden-faceswap.json")
    )
    local_wf = r"D:\dev\aigc\config\comfyui\default\workflows\wan22-golden-faceswap.json"

    paths = [repo_wf]
    if os.path.isfile(local_wf):
        paths.append(local_wf)

    input_spec = sf.WanStreamGoldenFaceSwap.INPUT_TYPES()
    # Count expected widget slots from INPUT_TYPES (non-link primitive/combo inputs + control_after_generate)
    link_types = {"WAN_STREAM_PLAN", "MODEL", "CONDITIONING", "VAE", "CLIP_VISION"}
    expected_slots = 0
    for section in ("required", "optional"):
        for _name, spec in input_spec.get(section, {}).items():
            t = spec[0]
            if isinstance(t, str) and t in link_types:
                continue
            expected_slots += 1
            if len(spec) > 1 and isinstance(spec[1], dict) and spec[1].get("control_after_generate"):
                expected_slots += 1
    assert expected_slots == 24

    for wf_ui in paths:
        assert os.path.isfile(wf_ui), f"Missing workflow UI JSON: {wf_ui}"
        with open(wf_ui, encoding="utf-8") as f:
            ui = json.load(f)
        n40_ui = next(nd for nd in ui["nodes"] if nd["id"] == 40)
        assert n40_ui["type"] == "WanStreamGoldenFaceSwap"
        wv = n40_ui["widgets_values"]
        assert len(wv) == expected_slots
        assert wv[0] == "face"
        assert wv[17] == 20
        assert wv[-2] == 16
        assert wv[-1] == "auto_sam2"
