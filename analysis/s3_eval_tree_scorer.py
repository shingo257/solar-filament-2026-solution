"""Cross-fit LightGBM scoring and tree-DP selection for the S3 node dataset."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_private_testset import load_gt
from s2_tree_oracle import TRAIN_ANN, official_score
from solar_filament.pipeline.component_tree import select_antichain_forest

DEFAULT_DATASET = Path("C:/work/solar_counterfactual/s3_tree_dataset.pkl")
DEFAULT_TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
EXCLUDE = {"fold", "file", "node_index", "target", "raw_mean_target", "_fit_target"}
FIT_TARGET = "_fit_target"


def load_shard(path: Path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def prepare_pack(tree_root: Path, fold: int, rows: pd.DataFrame):
    by_file = {k: v for k, v in rows.groupby("file", sort=False)}
    images = {}
    for path in sorted((tree_root / f"fold{fold}").glob("*.pkl.gz")):
        payload = load_shard(path)
        stem = payload["file"]
        nodes = payload["nodes"]
        if stem not in by_file:
            continue
        part = by_file[stem]
        score_index = np.zeros(len(nodes), dtype=np.int32) - 1
        for row_index, node_index in zip(part.index.values, part["node_index"].values):
            score_index[int(node_index)] = int(row_index)
        images[stem] = {
            "nodes": nodes,
            "children": [list(n["children"]) for n in nodes],
            "roots": [n["index"] for n in nodes if int(n["parent"]) < 0],
            "score_index": score_index,
        }
    return images


def dp_predictions(pack, scores: pd.Series, tau: float):
    out = {}
    for stem, image in pack.items():
        vals = np.zeros(len(image["nodes"]), dtype=np.float64)
        valid = image["score_index"] >= 0
        vals[valid] = scores.loc[image["score_index"][valid]].to_numpy(dtype=np.float64)
        selected = select_antichain_forest(image["children"], image["roots"], vals, tau=tau)
        out[stem] = [image["nodes"][i]["rle"] for i in selected]
    return out


def evaluate_selection(pack, scores, tau, fold_gt):
    return official_score(dp_predictions(pack, scores, tau), fold_gt)


def fit_seed_ensemble(train: pd.DataFrame, features: list[str], weights: pd.Series, n_estimators: int, predict_parts: list[pd.DataFrame], seed_count: int = 3, num_leaves: int = 15, min_child_samples: int = 60, learning_rate: float = 0.05):
    """Fit the reference-style three-seed LightGBM ensemble."""
    predictions = [np.zeros(len(part), dtype=np.float64) for part in predict_parts]
    first_model = None
    for seed in range(3407, 3407 + seed_count):
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            min_child_samples=min_child_samples, subsample=0.8, colsample_bytree=0.8,
            subsample_freq=1, reg_lambda=1.0, random_state=seed, n_jobs=8,
        )
        model.fit(train[features], train[FIT_TARGET], sample_weight=weights)
        if first_model is None:
            first_model = model
        for out, part in zip(predictions, predict_parts):
            out += model.predict(part[features])
    for out in predictions:
        out /= float(seed_count)
    return predictions, first_model


def fit_two_head_ensemble(train: pd.DataFrame, features: list[str], weights: pd.Series, n_estimators: int, predict_parts: list[pd.DataFrame], seed_count: int = 3, num_leaves: int = 15, min_child_samples: int = 60, learning_rate: float = 0.05):
    """Existence classifier x positive-IoU regressor, averaged over three seeds."""
    predictions = [np.zeros(len(part), dtype=np.float64) for part in predict_parts]
    positive = train[FIT_TARGET] > 0
    first_model = None
    for seed in range(3407, 3407 + seed_count):
        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            min_child_samples=min_child_samples, subsample=0.8, colsample_bytree=0.8,
            subsample_freq=1, reg_lambda=1.0, random_state=seed, n_jobs=8,
        )
        clf.fit(train[features], positive.astype(int), sample_weight=weights)
        reg = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            min_child_samples=min_child_samples, subsample=0.8, colsample_bytree=0.8,
            subsample_freq=1, reg_lambda=1.0, random_state=seed, n_jobs=8,
        )
        reg.fit(train.loc[positive, features], train.loc[positive, FIT_TARGET], sample_weight=weights.loc[positive])
        if first_model is None:
            first_model = clf
        for out, part in zip(predictions, predict_parts):
            out += clf.predict_proba(part[features])[:, 1] * np.maximum(reg.predict(part[features]), 0.0)
    for out in predictions:
        out /= float(seed_count)
    return predictions, first_model


def add_tree_shell_features(df: pd.DataFrame, tree_root: Path, folds: list[int] | tuple[int, ...] = (0, 2)) -> None:
    """Add exact probability-mass statistics of parent/child shell regions.

    Tree nodes store mass (the sum of foreground probability) and area.  Because
    nodes are nested, the mean support of the shell gained by moving to the
    parent -- or removed by moving to a child -- is available exactly without
    decoding any masks.  These features directly describe the local scale choice
    that tree-DP has to make.
    """
    row_lookup = {(int(r.fold), r.file, int(r.node_index)): r.Index for r in df.itertuples()}
    cols = [
        "parent_shell_mean", "parent_shell_contrast", "parent_shell_area_frac",
        "childmax_shell_mean", "childmax_shell_contrast", "childmax_shell_area_frac",
        "children_shell_mean", "children_shell_contrast", "children_area_frac",
        "parent_child_shell_delta",
    ]
    arrays = {col: np.full(len(df), np.nan, dtype=np.float64) for col in cols}
    for fold in folds:
        for path in sorted((tree_root / f"fold{fold}").glob("*.pkl.gz")):
            payload = load_shard(path)
            stem = payload["file"]
            nodes = payload["nodes"]
            n = len(nodes)
            row_indices = np.array([row_lookup.get((fold, stem, int(node["index"])), -1) for node in nodes], dtype=np.int64)
            valid_row = row_indices >= 0
            if not valid_row.any():
                continue
            area = np.asarray([n2["area"] for n2 in nodes], dtype=np.float64)
            mass = np.asarray([n2["mass"] for n2 in nodes], dtype=np.float64)
            mean_p = np.asarray([n2["mean_p"] for n2 in nodes], dtype=np.float64)
            parent = np.asarray([int(n2["parent"]) for n2 in nodes], dtype=np.int32)
            local = {col: np.full(n, np.nan, dtype=np.float64) for col in cols}

            has_parent = valid_row & (parent >= 0)
            pos = np.nonzero(has_parent)[0]
            par = parent[pos]
            shell_area = area[par] - area[pos]
            good = shell_area > 1
            pos_good, par_good = pos[good], par[good]
            shell_area_good = shell_area[good]
            shell_mean = (mass[par_good] - mass[pos_good]) / shell_area_good
            local["parent_shell_mean"][pos_good] = shell_mean
            local["parent_shell_contrast"][pos_good] = mean_p[pos_good] - shell_mean
            local["parent_shell_area_frac"][pos_good] = shell_area_good / np.maximum(area[par_good], 1.0)

            for node_pos, node in enumerate(nodes):
                if not valid_row[node_pos]:
                    continue
                children = [int(c) for c in node["children"]]
                if not children:
                    continue
                child = max(children, key=lambda c: area[c])
                shell_area = area[node_pos] - area[child]
                if shell_area > 1:
                    shell_mean = (mass[node_pos] - mass[child]) / shell_area
                    local["childmax_shell_mean"][node_pos] = shell_mean
                    local["childmax_shell_contrast"][node_pos] = mean_p[node_pos] - shell_mean
                    local["childmax_shell_area_frac"][node_pos] = shell_area / max(area[node_pos], 1.0)
                child_area = float(area[children].sum())
                child_mass = float(mass[children].sum())
                all_shell_area = area[node_pos] - child_area
                if all_shell_area > 1:
                    all_shell_mean = (mass[node_pos] - child_mass) / all_shell_area
                    local["children_shell_mean"][node_pos] = all_shell_mean
                    local["children_shell_contrast"][node_pos] = mean_p[node_pos] - all_shell_mean
                local["children_area_frac"][node_pos] = child_area / max(area[node_pos], 1.0)

            delta_mask = np.isfinite(local["parent_shell_mean"]) & np.isfinite(local["childmax_shell_mean"])
            local["parent_child_shell_delta"][delta_mask] = local["parent_shell_mean"][delta_mask] - local["childmax_shell_mean"][delta_mask]
            for col in cols:
                arrays[col][row_indices[valid_row]] = local[col][valid_row]
    for col in cols:
        df[col] = arrays[col]


def row_weights(rows: pd.DataFrame, gt: dict, mode: str) -> pd.Series:
    base = rows["file"].map(lambda fn: len(gt.get(fn, []))).astype(float)
    if mode == "record":
        return base
    if mode == "uniform":
        return pd.Series(1.0, index=rows.index)
    if mode == "invsqrt_nodes":
        return base / np.sqrt(rows["image_nodes"].clip(lower=1.0))
    if mode == "inv_nodes":
        return base / rows["image_nodes"].clip(lower=1.0)
    raise ValueError(mode)


def stable_half(file_name: str) -> int:
    return hashlib.md5(file_name.encode("utf-8")).digest()[0] & 1


def combine_official_scores(parts: list[dict]) -> dict:
    """Micro-combine official PQ summaries evaluated on disjoint image sets."""
    if len(parts) == 1:
        return parts[0]
    tp = int(sum(part["tp"] for part in parts))
    fp = int(sum(part["fp"] for part in parts))
    fn = int(sum(part["fn"] for part in parts))
    iou_sum = float(sum(part["sq"] * part["tp"] for part in parts))
    denominator = tp + 0.5 * fp + 0.5 * fn
    return {
        "pq": iou_sum / denominator if denominator else 0.0,
        "sq": iou_sum / tp if tp else 0.0,
        "rq": tp / denominator if denominator else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "denominator": denominator,
        "iou_threshold": parts[0].get("iou_threshold", 0.5),
        "metric_version": parts[0].get("metric_version", "official-v1-2026-08-15"),
    }


def evaluate_selection_multi(packs: dict, scores: pd.Series, tau: float, fold_gts: dict, folds: list[int] | tuple[int, ...]) -> dict:
    return combine_official_scores([
        evaluate_selection(packs[fold], scores, tau, fold_gts[fold])
        for fold in folds
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--out", type=Path, default=Path("analysis/s3_tree_scorer_results.json"))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--drop-regex", type=str, default="")
    parser.add_argument("--scores-out", type=Path, default=None)
    parser.add_argument("--two-head", action="store_true")
    parser.add_argument("--target-column", choices=["target", "raw_mean_target"], default="target")
    parser.add_argument("--extra-features", type=Path, action="append", default=[])
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--weight-mode", choices=["record", "uniform", "invsqrt_nodes", "inv_nodes"], default="record")
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--skip-inner-tau-selection", action="store_true", help="use fixed tau 0.25 without fitting inner cross-fit models")
    args = parser.parse_args()
    started = time.time()
    payload = pickle.load(open(args.dataset, "rb"))
    df = pd.DataFrame(payload["rows"])
    df[FIT_TARGET] = df[args.target_column].astype(float)
    for extra_path in args.extra_features:
        extra = pickle.load(open(extra_path, "rb"))
        before = len(df)
        df = df.merge(extra, on=["fold", "file", "node_index"], how="left", validate="one_to_one")
        if len(df) != before:
            raise RuntimeError(f"extra feature merge changed row count {before}->{len(df)}")
    add_tree_shell_features(df, args.tree_root, args.folds)
    # Explicit cross-detector and probability-map interactions.  LightGBM can
    # represent interactions, but these compact consensus/ratio terms make the
    # evidence easier to exploit at the modest dataset size.
    det_iou_cols = [f"det_{d}_max_iou" for d in ("prod", "yolo26", "sptal") if f"det_{d}_max_iou" in df]
    if len(det_iou_cols) == 3:
        vals = df[det_iou_cols]
        df["det_iou_mean3"] = vals.mean(axis=1, skipna=False)
        df["det_iou_min3"] = vals.min(axis=1, skipna=False)
        df["det_iou_std3"] = vals.std(axis=1, skipna=False)
        df["det_iou_prod3"] = vals.prod(axis=1, skipna=False)
    det_x_cols = [f"det_{d}_max_iou_x_conf" for d in ("prod", "yolo26", "sptal") if f"det_{d}_max_iou_x_conf" in df]
    if len(det_x_cols) == 3:
        vals = df[det_x_cols]
        df["det_iouconf_mean3"] = vals.mean(axis=1, skipna=False)
        df["det_iouconf_min3"] = vals.min(axis=1, skipna=False)
        df["det_iouconf_max3"] = vals.max(axis=1, skipna=False)
    if "fgmap_pb_mean" in df:
        df["fgmap_inside_ring_diff"] = df["fgmap_pb_mean"] - df["fgmap_ring_mean"]
        df["fgmap_inside_ring_ratio"] = df["fgmap_pb_mean"] / (df["fgmap_ring_mean"] + 1e-4)
        df["spine_fg_pb_ratio"] = df["spinemap_pb_mean"] / (df["fgmap_pb_mean"] + 1e-4)
        df["spine_fg_pb_diff"] = df["spinemap_pb_mean"] - df["fgmap_pb_mean"]
    features = [c for c in df.columns if c not in EXCLUDE]
    if args.drop_regex:
        features = [c for c in features if not re.search(args.drop_regex, c)]
    print(f"rows={len(df)} features={len(features)} positive={(df.target>0).mean():.3f}", flush=True)
    gt = load_gt(TRAIN_ANN)
    packs = {}
    fold_gts = {}
    for fold in args.folds:
        packs[fold] = prepare_pack(args.tree_root, fold, df[df.fold == fold])
        fold_gts[fold] = {stem: gt[stem] for stem in packs[fold]}
    results = {"features": features, "rows": len(df), "eval_folds": args.folds, "drop_regex": args.drop_regex, "fit_target": args.target_column, "num_leaves": args.num_leaves, "min_child_samples": args.min_child_samples, "learning_rate": args.learning_rate, "n_estimators": args.n_estimators, "weight_mode": args.weight_mode, "seed_count": args.seed_count, "folds": {}}
    crossfit_scores = []
    taus = [round(x, 2) for x in np.arange(0.05, 0.46, 0.05)]

    for test_fold in args.folds:
        train_folds = [fold for fold in args.folds if fold != test_fold]
        train = df[df.fold != test_fold].copy()
        test = df[df.fold == test_fold].copy()
        # Inner two-way cross-fit inside the train fold.  Tau is tuned only on
        # train-fold rows whose scores were produced by a model trained on the
        # complementary half, avoiding the optimistic in-sample tau scan.
        if args.skip_inner_tau_selection:
            best_tau, best_train = 0.25, None
            train_scan = {}
        else:
            train_files = sorted(train["file"].unique())
            validation_parts = []
            for half in (0, 1):
                validation_files = {fn for fn in train_files if stable_half(fn) == half}
                inner_val = train[train.file.isin(validation_files)].copy()
                inner_train = train[~train.file.isin(validation_files)].copy()
                inner_weights = row_weights(inner_train, gt, args.weight_mode)
                (inner_val_pred,), _ = (fit_two_head_ensemble if args.two_head else fit_seed_ensemble)(inner_train, features, inner_weights, args.n_estimators, [inner_val], args.seed_count, args.num_leaves, args.min_child_samples, args.learning_rate)
                validation_parts.append(pd.Series(inner_val_pred, index=inner_val.index))
            validation_score = pd.concat(validation_parts).sort_index()

            best_tau, best_train = None, None
            train_scan = {}
            for tau in taus:
                score = evaluate_selection_multi(packs, validation_score, tau, fold_gts, train_folds)
                train_scan[str(tau)] = score
                if best_train is None or score["pq"] > best_train["pq"]:
                    best_tau, best_train = tau, score

        weights = row_weights(train, gt, args.weight_mode)
        (train_pred, test_pred), model = (fit_two_head_ensemble if args.two_head else fit_seed_ensemble)(train, features, weights, args.n_estimators, [train, test], args.seed_count, args.num_leaves, args.min_child_samples, args.learning_rate)
        train_score = pd.Series(train_pred, index=train.index)
        test_score = pd.Series(test_pred, index=test.index)
        crossfit_scores.append(pd.DataFrame({"row_index": test.index, "score": test_score.values}))
        pearson = float(np.corrcoef(test_score, test.target)[0, 1])
        spearman = float(pd.Series(test_score.values).corr(pd.Series(test.target.values), method="spearman"))

        test_scores = {}
        for label, tau in (("fixed025", 0.25), ("train_tuned", best_tau)):
            score = evaluate_selection(packs[test_fold], test_score, tau, fold_gts[test_fold])
            score["tau"] = float(tau)
            score["prediction_instances"] = sum(len(v) for v in dp_predictions(packs[test_fold], test_score, tau).values())
            test_scores[label] = score
        importance_values = model.booster_.feature_importance(importance_type="gain")
        importance = sorted(zip(features, importance_values), key=lambda x: -x[1])[:15]
        results["folds"][str(test_fold)] = {
            "train_fold": train_folds[0] if len(train_folds) == 1 else train_folds,
            "pearson": pearson,
            "spearman": spearman,
            "best_train_tau": float(best_tau),
            "best_train_score": best_train,
            "train_tau_scan": train_scan,
            "tau_selection": "fixed025" if args.skip_inner_tau_selection else "two-way inner cross-fit within train fold",
            "test": test_scores,
            "top_importance": [[k, int(v)] for k, v in importance],
        }
        for label, score in test_scores.items():
            print(
                f"fold{test_fold} {label} tau={score['tau']:.2f} PQ={score['pq']:.4f} "
                f"SQ={score['sq']:.4f} RQ={score['rq']:.4f} corr={pearson:.3f}/{spearman:.3f}",
                flush=True,
            )
    if args.scores_out is not None:
        score_df = pd.concat(crossfit_scores).sort_index()
        score_df["fold"] = df.loc[score_df.row_index, "fold"].to_numpy()
        score_df["file"] = df.loc[score_df.row_index, "file"].to_numpy()
        score_df["node_index"] = df.loc[score_df.row_index, "node_index"].to_numpy()
        score_df["target"] = df.loc[score_df.row_index, "target"].to_numpy()
        with open(args.scores_out, "wb") as fh:
            pickle.dump(score_df, fh, protocol=pickle.HIGHEST_PROTOCOL)
    results["elapsed_sec"] = time.time() - started
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
