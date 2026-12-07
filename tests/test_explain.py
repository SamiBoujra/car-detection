"""Explanation helpers on small arrays with known answers (no GPU)."""

import numpy as np
import pytest
import torch

from cardetector.explain import GRID, box_share, cells, grey_cells, grid_pool, spearman, top_iou, yolo_input


def test_cells_cover_image():
    cs = cells(100, 130)
    assert len(cs) == GRID * GRID
    area = sum((b - a) * (d - c) for a, b, c, d in cs)
    assert area == 100 * 130


def test_grid_pool_and_grey():
    m = np.zeros((80, 80), np.float32)
    m[:10, :10] = 1.0                        # exactly the first cell
    p = grid_pool(m)
    assert p[0] == 1.0 and p[1:].sum() == 0
    img = np.zeros((80, 80, 3), np.uint8)
    assert (grey_cells(img, [0])[:10, :10] == 128).all() and grey_cells(img, [0])[10:, 10:].max() == 0


def test_rank_measures():
    a = np.arange(64, dtype=float)
    assert spearman(a, a) == pytest.approx(1.0) and spearman(a, -a) == pytest.approx(-1.0)
    assert top_iou(a, a) == 1.0 and top_iou(a, -a) == 0.0
    t = np.array([0, 0, 0, 1, 2.0])                  # ties get their average rank
    assert spearman(t, np.array([1, 1, 1, 2, 3.0])) == pytest.approx(1.0)
    assert np.isnan(spearman(np.zeros(5), t))


def test_box_share():
    m = np.ones((100, 100), np.float32)
    inside, area = box_share(m, (0, 0, 50, 100))
    assert inside == pytest.approx(0.5) and area == pytest.approx(0.5)


def test_yolo_letterbox_matches_ultralytics_rule():
    img = np.zeros((427, 640, 3), np.uint8)
    x, top, left = yolo_input(img)
    assert tuple(x.shape) == (3, 448, 640) and (top, left) == (10, 0)
    assert torch.isclose(x[0, 0, 0], torch.tensor(114 / 255))
