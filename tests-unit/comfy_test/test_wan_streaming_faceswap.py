"""Unit tests for O(1)-RAM streaming video face-swap nodes (streaming_faceswap.py)."""

from __future__ import annotations

import os
import subprocess
import types

import cv2
import numpy as np
import torch

from comfy_api.latest import InputImpl
from custom_nodes.wan_animate_prep import NODE_CLASS_MAPPINGS
from custom_nodes.wan_animate_prep.shot_identity import detect_shots
import custom_nodes.wan_animate_prep.streaming_faceswap as sf


def _make_synthetic_video(path: str, n_frames: int, w: int = 128, h: int = 96, fps: float = 24.0, with_audio: bool = False) -> None:
    ffmpeg = sf._find_ffmpeg()
    tmp_v = path + ".vid.mp4" if with_audio else path
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", "-preset", "ultrafast",
        tmp_v,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # 2 visually distinct shots split halfway
        if i < n_frames // 2:
            frame[:, :, 0] = min(255, 40 + (i * 3) % 180)
            frame[:, :, 1] = 180
            frame[:, :, 2] = 60
        else:
            frame[:, :, 0] = 30
            frame[:, :, 1] = 40
            frame[:, :, 2] = min(255, 80 + (i * 3) % 160)
        cv2.putText(frame, str(i), (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    rc = proc.wait(timeout=60)
    assert rc == 0, proc.stderr.read().decode("utf-8", "replace") if proc.stderr else rc

    if with_audio:
        dur = n_frames / fps
        mux = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", tmp_v,
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur:.3f}",
            "-c:v", "copy", "-c:a", "aac", "-shortest",
            path,
        ]
        res = subprocess.run(mux, capture_output=True, text=True, timeout=60, check=False)
        os.remove(tmp_v)
        assert res.returncode == 0, res.stderr


def test_streaming_nodes_registered():
    assert "WanStreamShotPlanAndAnchors" in NODE_CLASS_MAPPINGS
    assert "WanStreamGoldenFaceSwap" in NODE_CLASS_MAPPINGS


def test_detect_shots_streaming_matches_list_exactly(tmp_path):
    frames = []
    for i in range(40):
        f = np.full((96, 128, 3), (200, 40, 30) if i < 20 else (20, 60, 220), dtype=np.uint8)
        frames.append(f)
    list_shots = detect_shots(frames, cut_threshold=0.42, min_shot_frames=6)
    gen_shots = detect_shots((f for f in frames), cut_threshold=0.42, min_shot_frames=6)
    assert list_shots == gen_shots == [(0, 20), (20, 40)]


def test_streaming_reader_ring_overlap_and_force_rate(tmp_path):
    vid = str(tmp_path / "ring_test.mp4")
    _make_synthetic_video(vid, n_frames=60, w=128, h=96, fps=30.0, with_audio=False)

    # Full sequential reference
    ref_frames = []
    cap = cv2.VideoCapture(vid)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ref_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(ref_frames) == 60

    indices = list(range(60))
    with sf._StreamingVideoReader(vid, indices, target_wh=None, ring_size=12) as reader:
        seg0 = reader.read_range(0, 25)
        seg1 = reader.read_range(20, 45)
        seg2 = reader.read_range(40, 60)

    assert len(seg0) == 25 and len(seg1) == 25 and len(seg2) == 20
    # Exact frame-by-frame equality across overlapping reads with zero backward reopen
    for k in range(25):
        assert np.array_equal(seg0[k], ref_frames[k])
    for k in range(25):
        assert np.array_equal(seg1[k], ref_frames[20 + k])
    for k in range(20):
        assert np.array_equal(seg2[k], ref_frames[40 + k])

    # Verify force_rate=15 halves frame count and preserves duration sync
    sub_idx, out_fps = sf._compute_frame_indices(60, 30.0, 15.0)
    assert out_fps == 15.0 and len(sub_idx) == 30 and sub_idx[0] == 0 and sub_idx[-1] < 60


def test_ffmpeg_writer_encodes_and_muxes_audio(tmp_path):
    src = str(tmp_path / "src_audio.mp4")
    out = str(tmp_path / "out_audio.mp4")
    _make_synthetic_video(src, n_frames=36, w=128, h=96, fps=24.0, with_audio=True)
    assert sf._video_has_audio(sf._find_ffmpeg(), src)

    writer = sf._FfmpegVideoWriter(
        out_path=out,
        width=128,
        height=96,
        fps=24.0,
        crf=18,
        src_video_path=src,
        keep_audio=True,
    )
    t1 = torch.rand((18, 96, 128, 3), dtype=torch.float32)
    t2 = torch.rand((18, 96, 128, 3), dtype=torch.float32)
    writer.write_tensor_bhwc(t1)
    writer.write_tensor_bhwc(t2)
    final_path = writer.finalize()

    assert final_path == out and os.path.isfile(out)
    assert writer.frames_written == 36
    assert sf._video_has_audio(sf._find_ffmpeg(), out)
    w, h, _ = sf._probe_video_basic(out)
    assert (w, h) == (128, 96)

    cap = cv2.VideoCapture(out)
    cnt = 0
    while cap.read()[0]:
        cnt += 1
    cap.release()
    assert cnt == 36


def test_streaming_multi_segment_and_cutaway_orchestration(monkeypatch, tmp_path):
    """End-to-end orchestration verifying multi-segment prev_tail carry, shot reset, and exact frame count."""
    src = str(tmp_path / "multi_seg.mp4")
    n_total = 70  # Shot 0 [0..20) cutaway passthrough, Shot 1 [20..70) = 50f -> 3 segments of 1 window (21f, overlap 5)
    _make_synthetic_video(src, n_frames=n_total, w=128, h=96, fps=24.0, with_audio=True)

    # Mock heavy GPU ops cleanly so we test the exact streaming segmentation & stitching math
    monkeypatch.setattr(sf, "_release_gpu_memory", lambda: None)
    monkeypatch.setattr(sf.folder_paths, "get_output_directory", lambda: str(tmp_path))

    def fake_preprocess(src_frames_u8, gen_w, gen_h, **_kw):
        n = len(src_frames_u8)
        z3 = torch.zeros((n, gen_h, gen_w, 3), dtype=torch.float32)
        f3 = torch.zeros((n, 512, 512, 3), dtype=torch.float32)
        m = torch.ones((n, gen_h, gen_w), dtype=torch.float32)
        return z3, f3, z3, m, m

    monkeypatch.setattr(sf, "_preprocess_streaming_segment", fake_preprocess)

    seen_continue: list[bool] = []

    def fake_wan_exec(positive, negative, vae, width, height, length, batch, overlap, *_args, continue_motion=None, **_kw):
        seen_continue.append(continue_motion is not None)
        latent = {"samples": torch.zeros((1, 16, (length - 1) // 4 + 1, height // 8, width // 8))}
        return types.SimpleNamespace(result=(positive, negative, latent, 0, overlap, None))

    monkeypatch.setattr(sf.WanAnimateToVideo, "execute", staticmethod(fake_wan_exec))

    def fake_sample(model, seed, steps, cfg, sampler_name, scheduler, pos, neg, latent, pbar=None, denoise=1.0):
        if pbar is not None:
            for _ in range(steps):
                pbar.update(1)
        return latent

    monkeypatch.setattr(sf, "_sample_with_global_pbar", fake_sample)

    class _FakeDecoder:
        def decode(self, _vae, trimmed, **_kw):
            t = int(trimmed["samples"].shape[2])
            n_img = (t - 1) * 4 + 1
            return (torch.full((n_img, 48, 64, 3), 0.5, dtype=torch.float32),)

    monkeypatch.setattr(sf.nodes, "VAEDecode", _FakeDecoder)

    vsr_calls: list[int] = []

    def fake_vsr(gen_seg, enable_vsr, pbar=None, **_kw):
        vsr_calls.append(int(gen_seg.shape[0]))
        if pbar is not None:
            pbar.update(1)
        out_h = int(gen_seg.shape[1]) * (2 if enable_vsr else 1)
        out_w = int(gen_seg.shape[2]) * (2 if enable_vsr else 1)
        return torch.full((int(gen_seg.shape[0]), out_h, out_w, 3), 0.5, dtype=torch.float32)

    monkeypatch.setattr(sf, "_run_relayvsr_segment", fake_vsr)

    fake_clip = types.SimpleNamespace(encode_image=lambda img, crop=False: "clip_feat")
    stream_plan = {
        "video_path": src,
        "source_fps": 24.0,
        "output_fps": 24.0,
        "frame_indices": list(range(n_total)),
        "src_width": 128,
        "src_height": 96,
        "width": 64,
        "height": 48,
        "frame_count": n_total,
        "target_emb": None,
        "id_threshold": 0.32,
        "auto_lock_identity": False,
        "reference_image": torch.zeros((1, 48, 64, 3), dtype=torch.float32),
        "segments": [
            {"shot_id": 0, "start": 0, "end": 20, "has_target": False, "anchor_idx": 10, "anchor_image": None},
            {"shot_id": 1, "start": 20, "end": 70, "has_target": True, "anchor_idx": 40, "anchor_image": torch.zeros((1, 48, 64, 3))},
        ],
    }

    node = sf.WanStreamGoldenFaceSwap()
    res = node.run_streaming(
        stream_plan=stream_plan,
        wan_model=None,
        positive="pos",
        negative="neg",
        wan_vae=None,
        clip_vision=fake_clip,
        vsr_model=None,
        vsr_vae=None,
        mode="head",
        mask_pad=1.05,
        face_crop_scale=1.35,
        seed=42,
        steps=4,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        window_frames=21,
        overlap_frames=5,
        auto_window_by_res=False,
        enable_vsr=True,
        vsr_detail=1.0,
        vsr_chunk_frames=31,
        vsr_overlap_frames=4,
        preserve_outside_mask=True,
        blend_feather=8,
        segment_windows=1,
        filename_prefix="test_stream",
        crf=18,
        keep_audio=True,
    )

    assert "ui" in res and res["ui"]["animated"] == (True,)
    vid_obj, out_path = res["result"]
    assert isinstance(vid_obj, InputImpl.VideoFromFile)
    assert os.path.isfile(out_path)
    # Shot 1 (50f) with window=21, overlap=5, segment_windows=1 -> 3 segments: [20..41), [36..57), [52..70)
    assert seen_continue == [False, True, True]
    assert vsr_calls == [21, 21, 18]
    assert sf._video_has_audio(sf._find_ffmpeg(), out_path)

    cap = cv2.VideoCapture(out_path)
    out_cnt = 0
    while cap.read()[0]:
        out_cnt += 1
    cap.release()
    assert out_cnt == n_total
