"""Validate and extract a downloaded S1 Colab artifact tar."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", type=Path, default=Path("G:/マイドライブ/solar_filament_v30/artifacts/s1_probmap"))
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    root = args.artifact_root
    tar_path = root / "s1_output.tar"
    meta_path = root / "s1_output_tar.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual = sha256_file(tar_path)
    print(json.dumps({"expected": meta["sha256"], "actual": actual, "match": actual == meta["sha256"], "bytes": tar_path.stat().st_size}, indent=2))
    if actual != meta["sha256"]:
        raise SystemExit("artifact sha256 mismatch")
    if args.extract:
        out = root / "extracted"
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tf:
            tf.extractall(out, filter="data")
        print(f"extracted to {out}")
    for fold in (0, 2):
        eval_path = root / "extracted" / "s1_output" / f"eval_fold{fold}.json"
        if eval_path.exists():
            rec = json.loads(eval_path.read_text(encoding="utf-8"))
            row = rec["thresholds"].get("0.5", {})
            print(f"fold{fold} fixed-threshold PQ@0.5={row.get('pq')} tp={row.get('tp_count')} fp={row.get('fp_count')} fn={row.get('fn_count')}")


if __name__ == "__main__":
    main()
