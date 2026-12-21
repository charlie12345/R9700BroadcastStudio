"""Tests for virtual greenscreen upgrades, studio colour grading, overlays, and plate persistence."""
import numpy as np
import pytest
import torch

from r9700_broadcast.coretrack import _fill_holes_np, fuse_core
from r9700_broadcast.effects import Compositor, Settings, apply_color_match
from r9700_broadcast.matting import PlateAssist, guided_filter

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_rgb_guided_filter_snaps_isoluminant_color_edge():
    """Red (1,0,0) vs Green (0,1,0) have identical grayscale mean (1/3). A 3-channel RGB guided
    filter must snap cleanly to the colour boundary where a 1-channel grayscale guide smears."""
    H, W = 128, 128
    guide = torch.zeros(1, 3, H, W, device=DEV)
    guide[:, 0, :, :64] = 1.0          # left half: pure red (mean 1/3)
    guide[:, 1, :, 64:] = 1.0          # right half: pure green (mean 1/3)
    lo = torch.zeros(1, 1, 32, 32, device=DEV)
    lo[..., :16] = 1.0                 # coarse 4x-downsampled alpha step
    out_rgb = guided_filter(guide, lo, r=2, eps=1e-4)
    out_gray = guided_filter(guide.mean(1, keepdim=True), lo, r=2, eps=1e-4)
    assert out_rgb.shape == (1, 1, H, W)
    # RGB guided filter snaps sharply right across x=63 | x=64; grayscale guide blurs to ~0.5
    assert out_rgb[0, 0, 64, 63].item() > 0.90
    assert out_rgb[0, 0, 64, 64].item() < 0.10
    assert (out_rgb[0, 0, 64, 63] - out_rgb[0, 0, 64, 64]).item() > \
           (out_gray[0, 0, 64, 63] - out_gray[0, 0, 64, 64]).item() + 0.5


def test_plate_assist_save_and_load_roundtrip(tmp_path):
    torch.manual_seed(42)
    H, W = 144, 256
    plate = torch.rand(1, 3, H, W, device=DEV) * 0.5
    pa = PlateAssist()
    for _ in range(12):
        pa.add_sample(plate + 0.005 * torch.randn_like(plate), n_target=12)
    assert pa.ready
    path = str(tmp_path / "plate.pt")
    assert pa.save(path)

    pa2 = PlateAssist()
    assert not pa2.ready
    assert pa2.load(path, DEV)
    assert pa2.ready
    assert pa2.full_shape == pa.full_shape
    assert torch.allclose(pa2.plate, pa.plate, atol=1e-5)
    assert torch.allclose(pa2.noise, pa.noise, atol=1e-5)


def test_edge_refine_spill_suppress_and_interior_preservation():
    H, W = 108, 192
    src = torch.zeros(1, 3, H, W, device=DEV)
    src[:, 0] = 0.85                   # crisp red camera subject
    fgr = torch.zeros(1, 3, H, W, device=DEV)
    fgr[:, 1] = 0.70                   # distinct green fgr to prove core preserves src while edge uses fgr
    a = torch.zeros(1, 1, H, W, device=DEV)
    a[..., 20:90, 40:150] = 1.0        # solid interior
    a[..., 20:90, 150:154] = 0.5       # semi-transparent edge band

    c = Compositor()
    s = Settings(mode="green", decontaminate=True, edge_refine=0.4, spill_suppress=0.4,
                 light_wrap=0, clip_black=0, clip_white=1)
    out = c(src, a, fgr, s)
    assert out.shape == (1, 3, H, W) and torch.isfinite(out).all()
    # Solid interior keeps raw sharp camera pixels (red), not softened fgr
    assert out[0, 0, 55, 95].item() > 0.80
    assert out[0, 1, 55, 95].item() < 0.05


def test_color_grade_and_background_color_match():
    H, W = 108, 192
    src = torch.full((1, 3, H, W), 0.45, device=DEV)
    bg_cool = torch.zeros(1, 3, H, W, device=DEV)
    bg_cool[:, 2] = 0.90               # strong blue background
    bg_cool[:, 0] = 0.15
    bg_cool[:, 1] = 0.30
    a = torch.ones(1, 1, H, W, device=DEV)

    matched = apply_color_match(src, bg_cool, a, strength=1.0)
    # Subject picks up subtle cool blue bias compared to red channel
    assert matched[0, 2].mean() > matched[0, 0].mean()

    c = Compositor()
    c.set_background(bg_cool)
    s = Settings(mode="replace", exposure=0.25, contrast=1.1, saturation=1.2, temperature=0.3,
                 sharpen=0.3, skin_smooth=0.3, color_match=0.5, light_wrap=0)
    out = c(src, a, None, s)
    assert out.shape == (1, 3, H, W) and torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_lower_third_and_privacy_modes():
    pytest.importorskip("PyQt6")
    from PyQt6.QtGui import QGuiApplication
    _app = QGuiApplication.instance() or QGuiApplication(["x", "-platform", "offscreen"])  # noqa: F841
    from r9700_broadcast.overlays import LOWER_THIRD_POSITIONS, LOWER_THIRD_STYLES, render_lower_third

    for st in LOWER_THIRD_STYLES:
        for pos in LOWER_THIRD_POSITIONS:
            arr = render_lower_third(640, 360, "Alex Rivera", "Broadcast Host", st, pos)
            assert arr is not None and arr.shape == (360, 640, 4)
            assert arr[..., 3].max() > 200

    c = Compositor()
    src = torch.full((1, 3, 180, 320), 0.4, device=DEV)
    a = torch.ones(1, 1, 180, 320, device=DEV)

    # Lower third composited cleanly
    s = Settings(mode="off", lower_third_on=True, lower_third_name="R9700", lower_third_sub="Live")
    out_lt = c(src, a, None, s)
    assert (out_lt - src).abs().max() > 0.1

    # Freeze frame holds previous frame even when camera input changes
    s_frz = Settings(mode="off", privacy_mode="freeze")
    first = c(src, a, None, s_frz)
    src2 = torch.full((1, 3, 180, 320), 0.9, device=DEV)
    frozen = c(src2, a, None, s_frz)
    assert torch.allclose(frozen, first, atol=1e-5)

    # Privacy slate replaces output completely
    s_sl = Settings(mode="off", privacy_mode="slate", privacy_text="Back in 2 min")
    slate = c(src2, a, None, s_sl)
    assert slate.shape == src.shape and (slate - src2).abs().mean() > 0.3


def test_fill_holes_np_and_core_filled_equivalence():
    H, W = 270, 480
    mask = np.zeros((H, W), dtype=bool)
    mask[60:220, 120:360] = True
    mask[110:160, 180:260] = False     # enclosed interior hole
    filled = _fill_holes_np(mask)
    assert filled[120:150, 190:250].all()
    assert not filled[0:20, 0:20].any()

    core = torch.from_numpy(filled.astype(np.float32)).to(DEV)[None, None]
    alpha = torch.full((1, 1, 1080, 1920), 0.2, device=DEV)
    out = fuse_core(alpha, core, band_px=8.0, core_filled=True)
    assert out[..., 500:620, 760:1000].min() > 0.95
