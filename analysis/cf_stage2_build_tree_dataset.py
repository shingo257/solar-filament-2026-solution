"""Stage-2 counterfactual: component-tree + learned scoring + tree-DP selection.

Implements the winner architecture on our own candidate data:
  detector instances (v140 oof caches) -> noisy-or consensus probability map
  -> multi-level threshold scan -> component tree with extinction/persistence
  features -> LightGBM expected-IoU scoring -> exact tree-DP selection
  -> official PQ evaluation (compressed-RLE domain).

Usage: python cf_stage2_build_tree_dataset.py  (writes tree_node_dataset.pkl)
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from pycocotools import mask as mask_utils

V30 = Path(r"G:/マイドライブ/solar_filament_v30")
OUT = Path(r"C:/work/solar_counterfactual")
CACHE = V30 / "artifacts/v140_final_insurance/oof_caches"
LEVELS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

def cache_files(fold):
    out = []
    for f in sorted(CACHE.glob(f"*f{fold}_*.pkl")):
        out.append(f.name)
    return out

# fold membership from selection_dataset.pkl (built previously)
FOLD_OF = {}
rows_prev = pickle.load(open(OUT / "selection_dataset.pkl", "rb"))
for feats, _r in rows_prev:
    FOLD_OF[feats["file"]] = feats["fold"]


def load_caches(fold):
    per_image = {}
    for fname in cache_files(fold):
        data = pickle.load(open(CACHE / fname, "rb"))
        det = fname.split("_")[0]
        for name, conf, areas, raw, ref in data:
            stem = name.replace(".jpeg", "")
            ent = per_image.setdefault(stem, [])
            for i in range(len(ref)):
                ent.append((det, float(conf[i]), ref[i]))
    return per_image


def prob_map(instances, shape=(2048, 2048)):
    """Noisy-or consensus probability surface over all detector instances."""
    comp = np.ones(shape, np.float32)
    for det, c, rle in instances:
        m = mask_utils.decode(rle)
        comp *= (1.0 - c * m)
    return 1.0 - comp


def build_tree(P):
    """Multi-level threshold scan -> nodes with parent links.

    Returns list of node dicts: level, mask(bool), parent idx or -1, children idxs.
    Node identity at level l: connected component index. Link by max-overlap to
    the component at the next lower level.
    """
    nodes = []
    level_cc = []  # per level: (labels array, n)
    for lv in LEVELS:
        labels, n = ndimage.label(P >= lv)
        level_cc.append((labels, n))
    # node id = running index; store (level_idx, cc_id)
    id_of = {}
    for li, (labels, n) in enumerate(level_cc):
        for cc in range(1, n + 1):
            id_of[(li, cc)] = len(nodes)
            nodes.append(dict(level=li, cc=cc, parent=-1, children=[], labels=labels))
    # link: node at level li belongs to node at level li-1 sharing most pixels
    for li in range(1, len(LEVELS)):
        labels_hi, n_hi = level_cc[li]
        labels_lo, n_lo = level_cc[li - 1]
        for cc in range(1, n_hi + 1):
            idx = id_of[(li, cc)]
            pix = labels_hi == cc
            below = labels_lo[pix]
            below = below[below > 0]
            if len(below) == 0:
                continue
            parent_cc = int(np.bincount(below).argmax())
            pidx = id_of[(li - 1, parent_cc)]
            nodes[idx]["parent"] = pidx
            nodes[pidx]["children"].append(idx)
    return nodes, level_cc, id_of


def node_features(nodes, level_cc, id_of, P, instances):
    feats = []
    for idx, nd in enumerate(nodes):
        mask = nd["labels"] == nd["cc"]
        area = int(mask.sum())
        if area < 10:
            continue
        li = nd["level"]
        # persistence: highest level at which this component (tracked upward
        # through children chain) still exists as a separate component
        persist = li  # base: its own level
        node_in_probs = P[mask]
        ys, xs = np.nonzero(mask)
        h, w = P.shape
        cx, cy = xs.mean() / w, ys.mean() / h
        cent_r = float(np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2))
        bw = xs.max() - xs.min() + 1
        bh = ys.max() - ys.min() + 1
        aspect = max(bw, bh) / max(1, min(bw, bh))
        extent = area / float(bw * bh)
        # detector instances overlapping this node
        det_cover = set()
        max_conf = 0.0
        for det, c, rle in instances:
            if mask_utils.area(rle) == 0:
                continue
            inter = mask_utils.area(mask_utils.merge(
                [rle, {"size": list(P.shape), "counts": mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))}],
                intersect=True)) if False else None
            # cheaper: use bbox overlap test first
        # (cheap overlap via decoded small masks skipped here; done in match stage)
        feats.append(dict(idx=idx, level=li, level_frac=li / (len(LEVELS) - 1),
                          area=area, log_area=float(np.log10(area)),
                          aspect=float(aspect), extent=float(extent), cent_r=cent_r,
                          mass=float(node_in_probs.sum() / max(area, 1)),
                          peak=float(node_in_probs.max()),
                          mean_p=float(node_in_probs.mean())))
    return feats


def main():
    t0 = time.time()
    all_rows = []
    for fold in (0, 2):
        per_image = load_caches(fold)
        files = sorted(per_image)
        print(f"fold{fold}: {len(files)} images", flush=True)
        for k, stem in enumerate(files):
            inst = per_image[stem]
            P = prob_map(inst)
            nodes, level_cc, id_of = build_tree(P)
            # compute persistence: for each leaf-most node track chain depth
            # node exists upward while it has exactly-one-child chain; simple
            # measure: count of descendants + level span of subtree
            for nd in nodes:
                span = nd["level"]
                stack = list(nd["children"])
                maxlv = nd["level"]
                seen = set()
                while stack:
                    c = stack.pop()
                    if c in seen:
                        continue
                    seen.add(c)
                    maxlv = max(maxlv, nodes[c]["level"])
                    stack.extend(nodes[c]["children"])
                nd["subtree_max_level"] = maxlv
            feats = node_features(nodes, level_cc, id_of, P, inst)
            for f in feats:
                nd = nodes[f["idx"]]
                f["persistence"] = (nd["subtree_max_level"] - nd["level"]) / (len(LEVELS) - 1)
                f["n_children"] = len(nd["children"])
                f["parent"] = nd["parent"]
                f["children"] = list(nd["children"])
                f["file"] = stem
                f["fold"] = fold
                # store node mask as compressed RLE for later eval
                mask = (nd["labels"] == nd["cc"]).astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask))
                all_rows.append((f, rle))
            if (k + 1) % 50 == 0:
                print(f"  fold{fold} {k+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
        pickle.dump(all_rows, open(OUT / f"tree_node_dataset_f{fold}.pkl", "wb"))
        print(f"  fold{fold} checkpoint saved ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(all_rows, open(OUT / "tree_node_dataset.pkl", "wb"))
    print(f"done: {len(all_rows)} nodes in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
