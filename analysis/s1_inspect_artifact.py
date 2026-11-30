"""Validate and extract a downloaded S1 Colab artifact tar."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_view_cache(output_root: Path, sample_limit: int = 0, folds=(0, 2)) -> dict:
    report = {}
    for fold in folds:
        cache_dir = output_root / "view_cache" / f"fold{fold}"
        files = sorted(cache_dir.glob("*.npz"))
        rows = []
        for file_index, path in enumerate(files):
            if sample_limit and file_index >= sample_limit:
                break
            with np.load(path) as data:
                mean = data["mean"]
                views = data["views"]
                shape_ok = mean.shape == (2, 2048, 2048) and views.shape == (8, 2, 2048, 2048)
                recomputed = np.rint(views.astype(np.float32).mean(axis=0)).astype(np.uint8)
                diff = np.abs(recomputed.astype(np.int16) - mean.astype(np.int16))
                fg = mean[0].astype(np.float32) / 255.0
                rows.append(
                    {
                        "shape_ok": bool(shape_ok),
                        "mean_max_absdiff": int(diff.max()),
                        "mean_mismatch_frac": float((diff > 0).mean()),
                        "fg_mean": float(fg.mean()),
                        "fg_frac50": float((fg > 0.5).mean()),
                    }
                )
        if sample_limit:
            rows = rows[:sample_limit]
        report[str(fold)] = {
            "files": len(files),
            "sampled": len(rows),
            "shape_ok": bool(all(r["shape_ok"] for r in rows)),
            "mean_max_absdiff": max((r["mean_max_absdiff"] for r in rows), default=-1),
            "mean_mismatch_frac_max": max((r["mean_mismatch_frac"] for r in rows), default=0.0),
            "fg_mean_avg": float(np.mean([r["fg_mean"] for r in rows])) if rows else 0.0,
            "fg_frac50_avg": float(np.mean([r["fg_frac50"] for r in rows])) if rows else 0.0,
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", type=Path, default=Path("G:/マイドライブ/solar_filament_v30/artifacts/s1_probmap"))
    ap.add_argument("--artifact-prefix", default="s1_output")
    ap.add_argument("--extracted-name", default=None, help="directory name inside tar; defaults to artifact prefix")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--cache-sample", type=int, default=0, help="validate only this many npz files per fold; 0 means all")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    args = ap.parse_args()
    root = args.artifact_root
    tar_path = root / f"{args.artifact_prefix}.tar"
    meta_path = root / f"{args.artifact_prefix}_tar.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual = sha256_file(tar_path)
    print(json.dumps({"expected": meta["sha256"], "actual": actual, "match": actual == meta["sha256"], "bytes": tar_path.stat().st_size}, indent=2))
    if actual != meta["sha256"]:
        raise SystemExit("artifact sha256 mismatch")
    extracted_name = args.extracted_name or args.artifact_prefix
    if args.extract:
        out = root / "extracted"
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tf:
            tf.extractall(out, filter="data")
        print(f"extracted to {out}")
    output_root = root / "extracted" / extracted_name
    for fold in args.folds:
        eval_path = output_root / f"eval_fold{fold}.json"
        if eval_path.exists():
            rec = json.loads(eval_path.read_text(encoding="utf-8"))
            row = rec["thresholds"].get("0.5", {})
            print(f"fold{fold} fixed-threshold PQ@0.5={row.get('pq')} tp={row.get('tp_count')} fp={row.get('fp_count')} fn={row.get('fn_count')}")
        args_path = output_root / f"fold{fold}" / "args.json"
        if args_path.exists():
            train_args = json.loads(args_path.read_text(encoding="utf-8"))
            print(
                f"fold{fold} train args encoder={train_args.get('encoder_name')} "
                f"seed_base={train_args.get('seed_base')} steps={train_args.get('steps')} batch={train_args.get('batch_size')}"
            )
    if output_root.exists():
        report = validate_view_cache(output_root, sample_limit=args.cache_sample, folds=args.folds)
        print("view_cache_validation " + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
