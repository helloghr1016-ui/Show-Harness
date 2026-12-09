"""HUG's usable region: shared crop geometry and the display-only overlay."""

from types import SimpleNamespace

import numpy as np

from core.linker.hug_crop import (
    draw_hug_crop,
    hug_crop_polygon_raw,
    hug_crop_rect,
    hug_target_window,
)


def matcher(width=64, height=40):
    y, x = np.indices((height, width), dtype=np.float32)
    return SimpleNamespace(
        maps=[(x.copy(), y.copy()), (x.copy(), y.copy())],
        calibration=SimpleNamespace(size=(width, height)),
    )


def test_crop_rect_is_the_centered_square():
    assert hug_crop_rect(640, 395) == (122, 0, 395, 395)
    assert hug_crop_rect(395, 640) == (0, 122, 395, 395)


def test_target_window_shifts_to_contain_a_target_outside_the_centered_square():
    # The 20:12 run: grounded durian at x=524, 8 px outside the centered square.
    assert hug_target_window(640, 395, (524, 77), (470, 38, 80, 70)) == (245, 0, 395)


def test_target_window_is_none_when_the_centered_square_already_fits():
    assert hug_target_window(640, 395, (449, 122), (390, 90, 70, 60)) is None


def test_target_window_refuses_a_target_that_cannot_fit_one_square():
    assert hug_target_window(640, 395, (524, 77), (300, 20, 400, 70)) is None


def test_target_window_handles_a_tall_image():
    assert hug_target_window(395, 640, (100, 620), (60, 580, 80, 50)) == (0, 245, 395)


def test_polygon_follows_the_rectified_crop_boundary():
    polygon = hug_crop_polygon_raw(matcher())
    assert polygon is not None
    assert polygon[:, 0].min() == 12
    assert polygon[:, 0].max() == 51
    assert polygon[:, 1].min() == 0
    assert polygon[:, 1].max() == 39


def test_polygon_requires_rectification_maps():
    assert hug_crop_polygon_raw(SimpleNamespace(maps=None)) is None
    assert hug_crop_polygon_raw(SimpleNamespace()) is None


def test_overlay_is_a_display_only_copy():
    frame = np.zeros((40, 64, 3), np.uint8)
    polygon = hug_crop_polygon_raw(matcher())
    out = draw_hug_crop(frame, polygon, (64, 40))
    assert out is not frame
    assert not frame.any()
    assert out[0, 12].any()
    assert out[0, 51].any()


def test_overlay_scales_to_a_resized_preview():
    frame = np.zeros((80, 128, 3), np.uint8)
    polygon = hug_crop_polygon_raw(matcher())
    out = draw_hug_crop(frame, polygon, (64, 40))
    assert out is not None
    # The raw 64x40 frame is doubled into this preview, so the crop's left
    # boundary lands near x=24 rather than x=12.
    assert out[0, 24].any()
    assert out[0, 102].any()
