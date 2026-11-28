"""Unit tests for the S1 semantic probability-map utilities."""

from __future__ import annotations

import io
import zipfile

import numpy as np

from solar_filament.pipeline.probmap import (
    D4_VIEW_NAMES,
    apply_d4,
    compressed_npz_bytes,
    disk_stats,
    fixed_threshold_instances,
    invert_d4,
    normalize,
    rasterize_annotation_record,
    soft_targets_from_records,
    write_compressed_npz,
)


def test_soft_targets_average_records_and_rasterize_spine() -> None:
    height = width = 24
    records = [
        [
            {
                "segmentation": [[2, 2, 10, 2, 10, 8, 2, 8]],
                "spine": [2, 5, 10, 5],
                "bbox": [2, 2, 8, 6],
                "iscrowd": 0,
            }
        ],
        [
            {
                "segmentation": [[6, 2, 14, 2, 14, 8, 6, 8]],
                "spine": [6, 5, 14, 5],
                "bbox": [6, 2, 8, 6],
                "iscrowd": 0,
            }
        ],
    ]

    fg, spine = soft_targets_from_records(records, height, width)

    assert fg.dtype == np.float32
    assert spine.dtype == np.float32
    # x=7/8 are covered by both annotator rectangles, x=3 is covered only by the first.
    assert fg[4, 8] == 1.0
    assert fg[4, 3] == 0.5
    assert fg[15, 15] == 0.0
    assert spine[5, 8] == 1.0
    assert spine[5, 3] == 0.5


def test_rasterize_annotation_record_merges_polygons() -> None:
    ann = {
        "segmentation": [
            [1, 1, 5, 1, 5, 5, 1, 5],
            [7, 1, 11, 1, 11, 5, 7, 5],
        ],
        "spine": [],
        "iscrowd": 0,
    }
    mask, spine = rasterize_annotation_record(ann, 16, 16)
    assert mask.dtype == np.uint8
    assert mask[3, 3] == 1
    assert mask[3, 9] == 1
    assert mask[10, 10] == 0
    assert not spine.any()


def test_d4_roundtrip_all_views() -> None:
    x = np.arange(6 * 10, dtype=np.int16).reshape(6, 10)
    assert len(set(D4_VIEW_NAMES)) == 8
    for view in D4_VIEW_NAMES:
        np.testing.assert_array_equal(invert_d4(apply_d4(x, view), view), x)


def test_fixed_threshold_instances_separates_components_and_applies_min_area() -> None:
    prob = np.zeros((32, 32), dtype=np.float32)
    prob[3:8, 3:8] = 0.9
    prob[12:24, 12:28] = 0.8
    prob[27:29, 2:4] = 1.0

    masks = fixed_threshold_instances(prob, threshold=0.5, min_area=20)

    assert len(masks) == 2
    areas = sorted(int(m.sum()) for m in masks)
    assert areas == [25, 192]
    assert all(m.dtype == bool for m in masks)


def test_compressed_npz_roundtrip_and_deterministic_bytes(tmp_path) -> None:
    arrays = {
        "views": np.arange(8 * 2 * 4 * 5, dtype=np.uint8).reshape(8, 2, 4, 5),
        "mean": np.linspace(0, 255, 2 * 4 * 5, dtype=np.uint8).reshape(2, 4, 5),
    }
    first = compressed_npz_bytes(arrays)
    second = compressed_npz_bytes(arrays)
    assert first == second
    with zipfile.ZipFile(io.BytesIO(first)) as zf:
        assert sorted(zf.namelist()) == ["mean.npy", "views.npy"]

    path = tmp_path / "cache.npz"
    write_compressed_npz(path, arrays)
    loaded = np.load(path)
    np.testing.assert_array_equal(loaded["views"], arrays["views"])
    np.testing.assert_array_equal(loaded["mean"], arrays["mean"])


def test_disk_stats_normalize_is_clipped_and_deterministic() -> None:
    img = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    mean, std, threshold = disk_stats(img)
    assert std > 0
    assert 0 < threshold < 255
    x = normalize(img, mean, std)
    assert x.dtype == np.float32
    assert float(x.min()) >= -6.0
    assert float(x.max()) <= 4.0
    np.testing.assert_allclose(x, normalize(img, mean, std))
