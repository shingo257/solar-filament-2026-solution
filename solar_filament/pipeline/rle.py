"""Official compressed COCO RLE codec (pure Python, pycocotools-compatible).

Re-exports the V32 offline codec so callers do not depend on the overlap-cluster
repair helpers when they only need encode/decode.
"""

from __future__ import annotations

import numpy as np

from solar_filament.pipeline.v32_overlap_cluster import (
    HEIGHT,
    WIDTH,
    decode_compressed_counts,
    decode_mask,
    encode_compressed_counts,
    encode_mask,
)

def crop_rle_counts(
    mask: np.ndarray,
    x0: int,
    y0: int,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> list[int]:
    """Column-major RLE counts for a cropped mask placed on a full canvas.

    This avoids materialising a 2048x2048 dense mask for every small candidate
    component. The count list includes the trailing background run, matching
    the size invariant enforced by :func:`decode_mask` and pycocotools.
    """
    mask = np.asarray(mask).astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D crop mask, got {mask.shape}")
    intervals: list[tuple[int, int]] = []
    open_start = None
    open_end = None
    for crop_x in range(mask.shape[1]):
        ys = np.flatnonzero(mask[:, crop_x])
        if not ys.size:
            continue
        cuts = np.flatnonzero(np.diff(ys) > 1)
        starts = np.r_[ys[0], ys[cuts + 1]]
        ends = np.r_[ys[cuts] + 1, ys[-1] + 1]
        x = x0 + crop_x
        for y_start, y_end in zip(starts, ends):
            start = x * height + (y0 + int(y_start))
            end = x * height + (y0 + int(y_end))
            if open_end == start:
                open_end = end
            else:
                if open_start is not None:
                    intervals.append((open_start, open_end))
                open_start, open_end = start, end
    if open_start is not None:
        intervals.append((open_start, open_end))
    counts: list[int] = []
    pos = 0
    for start, end in intervals:
        counts.extend((start - pos, end - start))
        pos = end
    counts.append(height * width - pos)
    return counts


def encode_crop_mask(
    mask: np.ndarray,
    x0: int,
    y0: int,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> str:
    """Compressed official RLE text for a cropped mask on a full canvas."""
    return encode_compressed_counts(crop_rle_counts(mask, x0, y0, height, width))


__all__ = [
    "HEIGHT",
    "WIDTH",
    "crop_rle_counts",
    "decode_compressed_counts",
    "decode_mask",
    "encode_compressed_counts",
    "encode_crop_mask",
    "encode_mask",
]
