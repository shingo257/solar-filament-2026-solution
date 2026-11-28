"""Stage-2 eval: learned scoring + tree-DP selection on component-tree nodes."""
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from pycocotools import mask as mask_utils

V30 = Path(r"G:/マイドライブ/solar_filament_v30")
OUT = Path(r"C:/work/solar_counterfactual")

coco = json.load(open(V30 / "competition_data/MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"))
images = {im["id"]: im for im in coco["images"]}
file_to_ids = {}
for iid, im in images.items():
    file_to_ids.setdefault(Path(im["file_name"]).stem, []).append(iid)
annotations = {}
for a in coco["annotations"]:
    annotations.setdefault(a["image_id"], []).append(a)


def to_rle(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        return mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    if isinstance(seg.get("counts"), list):
        return mask_utils.frPyObjects(seg, h, w)
    rle = dict(seg)
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode()
    return rle


gt_rles = {}
for iid, im in images.items():
    gt_rles[iid] = [to_rle(a, int(im["height"]), int(im["width"])) for a in annotations.get(iid, []) if not a.get("iscrowd", 0)]

rows = pickle.load(open(OUT / "tree_node_dataset.pkl", "rb"))
print(f"nodes: {len(rows)}", flush=True)

by_file = defaultdict(list)
for f, rle in rows:
    by_file[f["file"]].append((f, rle))

print("computing targets...", flush=True)
for stem, items in by_file.items():
    for f, rle in items:
        vals = []
        for iid in file_to_ids.get(stem, []):
            tr = gt_rles[iid]
            if not tr:
                continue
            v = np.asarray(mask_utils.iou([rle], tr, [0] * len(tr)), np.float64).ravel()
            vals.append(float(v.max()) if v.size else 0.0)
        b = float(np.mean(vals)) if vals else 0.0
        f["target"] = b if b > 0.5 else 0.0
        f["best_iou"] = b

df = pd.DataFrame([f for f, _r in rows])
print("positive rate:", round((df.target > 0).mean(), 3), flush=True)
print("by level:", df.groupby("level").apply(lambda g: round((g.target > 0).mean(), 2), include_groups=False).to_dict(), flush=True)

FEATURES = ["level_frac", "log_area", "aspect", "extent", "cent_r", "mass", "peak", "mean_p", "persistence", "n_children"]
params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=3407)
df["score"] = 0.0
for test_fold, train_fold in ((2, 0), (0, 2)):
    tr = df[df.fold == train_fold]
    te = df[df.fold == test_fold]
    m = lgb.LGBMRegressor(**params).fit(tr[FEATURES], tr.target)
    pred = m.predict(te[FEATURES])
    df.loc[te.index, "score"] = pred
    corr = np.corrcoef(pred, te.target)[0, 1]
    imp = sorted(zip(FEATURES, m.feature_importances_), key=lambda x: -x[1])[:6]
    print(f"[f{train_fold}->f{test_fold}] corr {corr:.3f} top {imp}", flush=True)
for i, (f, _r) in enumerate(rows):
    f["score"] = float(df.iloc[i]["score"])


def official(pred_map):
    si = tp = fp = fn_ = 0.0
    for fn, pred in pred_map.items():
        for iid in file_to_ids.get(fn, []):
            tr = gt_rles[iid]
            if not tr:
                fp += len(pred)
                continue
            if not pred:
                fn_ += len(tr)
                continue
            mat = np.asarray(mask_utils.iou(pred, tr, [0] * len(tr)), np.float64).T
            hits = mat > 0.5
            si += float(mat[hits].sum())
            tp += int(hits.sum())
            fp += int((hits.sum(0) == 0).sum())
            fn_ += int((hits.sum(1) == 0).sum())
    tp, fp, fn_ = int(round(tp)), int(round(fp)), int(round(fn_))
    den = tp + 0.5 * fp + 0.5 * fn_
    return dict(pq=si / den, sq=si / max(tp, 1), rq=tp / den, tp=tp, fp=fp, fn=fn_)


def tree_dp_select(items, key, tau):
    fmap = {f["idx"]: (f, rle) for f, rle in items}
    children_of = {}
    for f, rle in items:
        children_of[f["idx"]] = [c for c in f.get("children", []) if c in fmap]
    roots = [f["idx"] for f, rle in items if f.get("parent", -1) not in fmap]
    sys.setrecursionlimit(20000)
    out = []
    memo = {}

    def solve(u):
        if u in memo:
            return memo[u]
        f, rle = fmap[u]
        keep = f[key] if f[key] >= tau else -1e9
        drop = sum(solve(c)[0] for c in children_of.get(u, []))
        res = (keep, True) if keep >= drop else (drop, False)
        memo[u] = res
        return res

    def emit(u):
        val, take = solve(u)
        if take and val > -1e8:
            out.append(fmap[u][1])
        else:
            for c in children_of.get(u, []):
                emit(c)

    for r in roots:
        emit(r)
    return [r for r in out if mask_utils.area(r) >= 20]


def build(fold, key, tau, selector):
    out = {}
    for stem, items in by_file.items():
        if items[0][0]["fold"] != fold:
            continue
        out[stem] = selector(items, key, tau)
    return out


def greedy_select(items, key, tau):
    sel = [(f[key], rle) for f, rle in items if f[key] >= tau]
    sel.sort(key=lambda x: -x[0])
    kept = []
    union = None
    for sc, rle in sel:
        if union is not None and mask_utils.area(mask_utils.merge([union, rle], intersect=True)) > 0:
            continue
        if mask_utils.area(rle) < 20:
            continue
        kept.append(rle)
        union = rle if union is None else mask_utils.merge([union, rle], intersect=False)
    return kept


def oracle_select(items, key=None, tau=None):
    kept = []
    union = None
    cands = sorted(items, key=lambda x: -x[0].get("best_iou", 0))
    for f, rle in cands:
        if f.get("best_iou", 0) <= 0.5:
            continue
        if union is not None and mask_utils.area(mask_utils.merge([union, rle], intersect=True)) > 0:
            continue
        if mask_utils.area(rle) < 20:
            continue
        kept.append(rle)
        union = rle if union is None else mask_utils.merge([union, rle], intersect=False)
    return kept


print("evaluating...", flush=True)
for fold in (0, 2):
    om = {}
    for stem, items in by_file.items():
        if items[0][0]["fold"] == fold:
            om[stem] = oracle_select(items)
    mo = official(om)
    print(f"[fold{fold}] ORACLE tree-node PQ {mo['pq']:.4f} SQ {mo['sq']:.4f} RQ {mo['rq']:.4f}", flush=True)

for fold in (0, 2):
    for tau in (0.3, 0.5):
        m = official(build(fold, "peak", tau, greedy_select))
        print(f"[fold{fold}] rule peak>={tau}: PQ {m['pq']:.4f} TP {m['tp']} FP {m['fp']}", flush=True)

for test_fold, train_fold in ((2, 0), (0, 2)):
    best = (0.25, -1)
    for t in np.arange(0.10, 0.45, 0.05):
        m = official(build(train_fold, "score", float(t), tree_dp_select))
        if m["pq"] > best[1]:
            best = (float(t), m["pq"])
    tau = best[0]
    m = official(build(test_fold, "score", tau, tree_dp_select))
    print(f"[fold{test_fold}] LEARNED+treeDP tau={tau:.2f}: PQ {m['pq']:.4f} SQ {m['sq']:.4f} RQ {m['rq']:.4f} TP {m['tp']} FP {m['fp']} FN {m['fn']} (train best {best[1]:.4f})", flush=True)
    mg = official(build(test_fold, "score", tau, greedy_select))
    print(f"[fold{test_fold}] LEARNED+greedy same tau: PQ {mg['pq']:.4f}", flush=True)
print("done", flush=True)
