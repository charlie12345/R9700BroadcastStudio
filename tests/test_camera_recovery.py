"""Regression tests for camera busy-spin, USB disconnect release, and auto-reconnect."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import torch

from r9700_broadcast import media, pipeline


class _DeadCap:
    """Mock V4L2 capture that opens successfully but never produces a frame."""

    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 60.0
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1920.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 1080.0
        return 0.0

    def read(self):
        return False, None

    def release(self):
        self.released = True


class _LiveCap:
    """Mock V4L2 capture that delivers frames until fail_event is set."""

    def __init__(self, fail_event: threading.Event | None = None):
        self.released = False
        self.fail_event = fail_event

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 60.0
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 64.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 48.0
        return 0.0

    def read(self):
        if self.fail_event is not None and self.fail_event.is_set():
            return False, None
        time.sleep(0.005)
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class _DummyEngine:
    def reset(self):
        pass


class _DummyFramer:
    def reset(self):
        pass


class _DummyCompositor:
    def __init__(self):
        self.framer = _DummyFramer()
        self.cameo = _DummyFramer()
        self.out_alpha = None
        self.last_refined_alpha = None


class _DummyStudio:
    def __init__(self):
        self.device = torch.device("cpu")
        self.engine = _DummyEngine()
        self.compositor = _DummyCompositor()
        self.engine_kind = "dummy"
        self.settings = type("S", (), {"mirror": False})()

    def upload(self, frame):
        return torch.zeros((1, 3, frame.shape[0], frame.shape[1]), dtype=torch.float32)

    def process_tensor(self, src):
        return src, None, None, src

    def close(self):
        pass


def test_framesource_read_does_not_busy_spin_before_first_frame(monkeypatch):
    cap = _DeadCap()
    monkeypatch.setattr(media.cv2, "VideoCapture", lambda *a, **k: cap)
    monkeypatch.setattr(media.os.path, "exists", lambda p: True)
    monkeypatch.setattr(media, "camera_name", lambda dev: "Mock Cam")
    monkeypatch.setattr(media.FrameSource, "DISCONNECT_SEC", 5.0)

    src = media.FrameSource("/dev/video99", 1920, 1080, 60)
    try:
        t0 = time.perf_counter()
        seq, frame = src.read(-1, timeout=0.15)
        elapsed = time.perf_counter() - t0
        assert frame is None
        assert seq == -1
        assert elapsed >= 0.10, f"read(-1) busy-spun in {elapsed:.4f}s instead of waiting"
    finally:
        src.close()


def test_framesource_releases_fd_on_disconnect_and_wakes_reader(monkeypatch):
    cap = _DeadCap()
    monkeypatch.setattr(media.cv2, "VideoCapture", lambda *a, **k: cap)
    monkeypatch.setattr(media.os.path, "exists", lambda p: False)
    monkeypatch.setattr(media, "camera_name", lambda dev: "OBSBOT Tiny SE")

    src = media.FrameSource("/dev/video0", 1920, 1080, 60)
    try:
        t0 = time.perf_counter()
        seq, frame = src.read(-1, timeout=2.0)
        elapsed = time.perf_counter() - t0
        assert frame is None
        assert seq == -1
        assert elapsed < 1.0
        assert src.disconnected is True
        assert cap.released is True
    finally:
        src.close()


def test_pipeline_auto_reconnects_when_camera_moves_video0_to_video1(monkeypatch):
    disconnect = threading.Event()
    caps: dict[str, _LiveCap] = {}
    reconnected: list[str] = []
    previews: list[tuple] = []
    errors: list[str] = []
    available_cams: list[tuple[str, str]] = [("/dev/video0", "OBSBOT Tiny SE (/dev/video0)")]

    def fake_vc(uri, *args, **kwargs):
        if uri == "/dev/video0":
            c = _LiveCap(disconnect)
        elif uri == "/dev/video1":
            c = _LiveCap(None)
        else:
            raise AssertionError(f"unexpected uri {uri}")
        caps[uri] = c
        return c

    monkeypatch.setattr(media.cv2, "VideoCapture", fake_vc)
    monkeypatch.setattr(media, "camera_name", lambda dev: "OBSBOT Tiny SE")
    monkeypatch.setattr(pipeline, "camera_name", lambda dev: "OBSBOT Tiny SE")
    monkeypatch.setattr(pipeline, "list_cameras", lambda: list(available_cams))
    monkeypatch.setattr(
        media.os.path,
        "exists",
        lambda p: (not disconnect.is_set()) if p == "/dev/video0" else p == "/dev/video1",
    )

    # Avoid real CUDA context in unit test
    class _NullCtx:
        def __enter__(self): return None
        def __exit__(self, *a): return False

    class _FakeEvent:
        def record(self): pass
        def synchronize(self): pass

    monkeypatch.setattr(pipeline.torch.cuda, "device", lambda d: _NullCtx())
    monkeypatch.setattr(pipeline.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        pipeline.LivePipeline,
        "_ensure_ring",
        lambda self, h, w: setattr(
            self,
            "_ring",
            [(torch.empty((h, w, 4), dtype=torch.uint8), _FakeEvent()) for _ in range(self.RING)],
        ),
    )

    pipe = pipeline.LivePipeline(
        _DummyStudio(),
        on_preview=lambda bgra, a: previews.append((bgra.shape, a)),
        on_error=lambda m: errors.append(m),
        on_source_change=lambda u: reconnected.append(u),
        preview_fps=120,
    )
    try:
        pipe.set_source("/dev/video0", 64, 48, 60)
        deadline = time.perf_counter() + 3.0
        while not previews and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert previews, f"never got initial frame; errors={errors}"

        # Simulate USB disconnect on /dev/video0 and re-enumeration on /dev/video1
        available_cams[:] = [("/dev/video1", "OBSBOT Tiny SE (/dev/video1)")]
        disconnect.set()

        deadline = time.perf_counter() + 4.0
        while not reconnected and time.perf_counter() < deadline:
            time.sleep(0.05)

        assert reconnected == ["/dev/video1"], f"reconnected={reconnected}, errors={errors}"
        assert caps["/dev/video0"].released is True
        before = len(previews)
        deadline = time.perf_counter() + 2.0
        while len(previews) <= before and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert len(previews) > before, "no new frames arrived after auto-reconnect"
    finally:
        pipe.stop()


def test_in_queue_args_respects_ffmpeg_capability(monkeypatch):
    media._ffmpeg_accepts_input_thread_queue_size.cache_clear()
    monkeypatch.setattr(media, "_ffmpeg_accepts_input_thread_queue_size", lambda: False)
    assert media._in_queue_args(64) == []
    monkeypatch.setattr(media, "_ffmpeg_accepts_input_thread_queue_size", lambda: True)
    assert media._in_queue_args(64) == ["-thread_queue_size", "64"]


def test_recorder_close_does_not_deadlock_if_ffmpeg_exits_early(tmp_path, monkeypatch):
    class _DeadProc:
        def __init__(self):
            class _DeadStdin:
                def write(self, _data):
                    raise BrokenPipeError("ffmpeg exited")
                def close(self):
                    pass
            self.stdin = _DeadStdin()

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(media.subprocess, "Popen", lambda *a, **k: _DeadProc())
    rec = media.Recorder(str(tmp_path / "out.mp4"), 64, 48, 30, codec="h264", audio=None)
    frame = np.zeros((48, 64, 4), dtype=np.uint8)
    for _ in range(20):
        rec.send_bgra(frame)
    t0 = time.perf_counter()
    rec.close()
    assert time.perf_counter() - t0 < 2.0

