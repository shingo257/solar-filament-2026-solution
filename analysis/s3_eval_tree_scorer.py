"""Cross-fit LightGBM scoring and tree-DP selection for the S3 node dataset."""

from __future__ import annotations

import argparse
import gzip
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
EXCLUDE = {"fold", "file", "node_index", "target", "raw_mean_target"}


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--out", type=Path, default=Path("analysis/s3_tree_scorer_results.json"))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--drop-regex", type=str, default="")
    args = parser.parse_args()
    started = time.time()
    payload = pickle.load(open(args.dataset, "rb"))
    df = pd.DataFrame(payload["rows"])
    features = [c for c in df.columns if c not in EXCLUDE]
    if args.drop_regex:
        features = [c for c in features if not re.search(args.drop_regex, c)]
    print(f"rows={len(df)} features={len(features)} positive={(df.target>0).mean():.3f}", flush=True)
    gt = load_gt(TRAIN_ANN)
    packs = {}
    fold_gts = {}
    for fold in (0, 2):
        packs[fold] = prepare_pack(args.tree_root, fold, df[df.fold == fold])
        fold_gts[fold] = {stem: gt[stem] for stem in packs[fold]}
    results = {"features": features, "rows": len(df), "folds": {}}
    taus = [round(x, 2) for x in np.arange(0.05, 0.46, 0.05)]

    for test_fold, train_fold in ((0, 2), (2, 0)):
        train = df[df.fold == train_fold].copy()
        test = df[df.fold == test_fold].copy()
        weights = train["file"].map(lambda fn: len(gt.get(fn, []))).astype(float)
        train_pred = np.zeros(len(train), dtype=np.float64)
        test_pred = np.zeros(len(test), dtype=np.float64)
        models = []
        for seed in (3407, 3408, 3409):
            model = lgb.LGBMRegressor(
                n_estimators=args.n_estimators, learning_rate=0.05, num_leaves=15,
                min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
                subsample_freq=1, reg_lambda=1.0, random_state=seed, n_jobs=8,
            )
            model.fit(train[features], train.target, sample_weight=weights)
            train_pred += model.predict(train[features])
            test_pred += model.predict(test[features])
            models.append(model)
        train_pred /= 3.0
        test_pred /= 3.0
        model = models[0]
        train_score = pd.Series(train_pred, index=train.index)
        test_score = pd.Series(test_pred, index=test.index)
        pearson = float(np.corrcoef(test_score, test.target)[0, 1])
        spearman = float(pd.Series(test_score.values).corr(pd.Series(test.target.values), method="spearman"))

        best_tau, best_train = None, None
        train_scan = {}
        for tau in taus:
            score = evaluate_selection(packs[train_fold], train_score, tau, fold_gts[train_fold])
            train_scan[str(tau)] = score
            if best_train is None or score["pq"] > best_train["pq"]:
                best_tau, best_train = tau, score
        test_scores = {}
        for label, tau in (("fixed025", 0.25), ("train_tuned", best_tau)):
            score = evaluate_selection(packs[test_fold], test_score, tau, fold_gts[test_fold])
            score["tau"] = float(tau)
            score["prediction_instances"] = sum(len(v) for v in dp_predictions(packs[test_fold], test_score, tau).values())
            test_scores[label] = score
        importance = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])[:15]
        results["folds"][str(test_fold)] = {
            "train_fold": train_fold,
            "pearson": pearson,
            "spearman": spearman,
            "best_train_tau": float(best_tau),
            "best_train_score": best_train,
            "train_tau_scan": train_scan,
            "test": test_scores,
            "top_importance": [[k, int(v)] for k, v in importance],
        }
        for label, score in test_scores.items():
            print(
                f"fold{test_fold} {label} tau={score['tau']:.2f} PQ={score['pq']:.4f} "
                f"SQ={score['sq']:.4f} RQ={score['rq']:.4f} corr={pearson:.3f}/{spearman:.3f}",
                flush=True,
            )
    results["elapsed_sec"] = time.time() - started
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
