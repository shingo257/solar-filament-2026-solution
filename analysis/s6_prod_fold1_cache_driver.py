"""Local driver for the fold-1 prod detector cache Colab job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

COLAB = Path.home() / ".local" / "bin" / "colab.exe"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("G:/マイドライブ/solar_filament_v30/artifacts/v140_final_insurance/oof_caches")
REFINER_F1 = Path("C:/work/solar_counterfactual/refiner_fold1_best_model.pt")
REFERENCE_F0 = Path("G:/マイドライブ/solar_filament_v30/artifacts/v140_final_insurance/oof_caches/prod_f0_hflip_ab8810916e34.pkl")


def run(cmd, *, check=True, capture=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(
        list(map(str, cmd)),
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def usage() -> str:
    try:
        proc = run([COLAB, "usage"], capture=True, check=False)
        return (proc.stdout or "").strip()
    except Exception as exc:
        return f"usage unavailable: {exc}"


def package_payload(dest: Path) -> None:
    required = [
        REPO / "weights" / "yolo_fold0_best.pt",
        REPO / "weights" / "yolo_fold1_best.pt",
        REFINER_F1,
        REFERENCE_F0,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing payload inputs: " + ", ".join(missing))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted((REPO / "solar_filament").rglob("*.py")):
            zf.write(path, path.relative_to(REPO))
        for rel in [
            "analysis/s6_prod_fold1_cache_colab.py",
            "data/grouped_folds_train.csv",
            "weights/yolo_fold0_best.pt",
            "weights/yolo_fold1_best.pt",
        ]:
            zf.write(REPO / rel, rel)
        zf.write(REFINER_F1, "weights/refiner_fold1_best_model.pt")
        zf.write(REFERENCE_F0, "reference/prod_f0_hflip.pkl")
    print(f"packaged {dest} bytes={dest.stat().st_size}", flush=True)


def upload_package_chunked(package: Path, session: str, chunk_bytes: int = 24 * 1024 * 1024, retries: int = 3) -> None:
    """Upload a large payload in retryable chunks; the remote script reassembles it."""
    chunk_dir = package.parent / f"{package.stem}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    with package.open("rb") as src:
        index = 0
        while True:
            payload = src.read(chunk_bytes)
            if not payload:
                break
            path = chunk_dir / f"{package.name}.part{index:03d}"
            path.write_bytes(payload)
            chunks.append(path)
            index += 1
    print(f"uploading {package} as {len(chunks)} chunks", flush=True)
    for index, path in enumerate(chunks):
        remote = f"/content/{package.name}.part{index:03d}"
        for attempt in range(1, retries + 1):
            proc = run([COLAB, "upload", path, remote, "-s", session], check=False, capture=True)
            if proc.returncode == 0:
                break
            print(f"chunk {index} upload attempt {attempt} failed: {(proc.stdout or '')[-500:]}", flush=True)
            if attempt == retries:
                raise RuntimeError(f"failed to upload chunk {index} after {retries} attempts")
        print(f"uploaded chunk {index + 1}/{len(chunks)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="s6prodf1")
    parser.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "H100", "A100"])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--package", type=Path, default=Path.home() / "AppData/Local/Temp/solar_repo_s6.zip")
    parser.add_argument("--reuse-session", action="store_true")
    args = parser.parse_args()
    if not COLAB.exists():
        raise FileNotFoundError(f"colab CLI not found: {COLAB}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    package_payload(args.package)

    yolo_sha = sha256_file(REPO / "weights" / "yolo_fold1_best.pt")
    cache_name = f"prod_f1_hflip_{yolo_sha[:12]}.pkl"
    receipt = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "session": args.session,
        "gpu": args.gpu,
        "cache_name": cache_name,
        "pre_usage": usage(),
    }
    print(receipt["pre_usage"], flush=True)
    rc = 1
    session_ready = False
    try:
        if not args.reuse_session:
            run([COLAB, "new", "-s", args.session, "--gpu", args.gpu])
        session_ready = True
        upload_package_chunked(args.package, args.session)
        run([COLAB, "upload", Path.home() / ".kaggle" / "kaggle.json", "/content/kaggle.json", "-s", args.session])
        started = time.time()
        proc = run([
            COLAB, "exec", "-s", args.session,
            "-f", REPO / "analysis" / "s6_prod_fold1_cache_colab.py",
            "--timeout", "0",
        ], check=False)
        rc = proc.returncode
        receipt["exec_returncode"] = rc
        receipt["exec_hours"] = (time.time() - started) / 3600
        if rc == 0:
            local_cache = args.out_dir / cache_name
            local_manifest = args.out_dir / "prod_f1_cache_manifest.json"
            run([COLAB, "download", f"/content/{cache_name}", local_cache, "-s", args.session])
            run([COLAB, "download", "/content/prod_f1_cache_manifest.json", local_manifest, "-s", args.session])
            receipt["artifact_local"] = str(local_cache)
            receipt["artifact_bytes"] = local_cache.stat().st_size
            receipt["artifact_sha256"] = sha256_file(local_cache)
            receipt["manifest_local"] = str(local_manifest)
    finally:
        receipt["post_usage_before_stop"] = usage()
        print(receipt["post_usage_before_stop"], flush=True)
        if session_ready:
            run([COLAB, "stop", "-s", args.session], check=False)
        receipt["post_usage_after_stop"] = usage()
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt_path = args.out_dir / "prod_f1_cache_colab_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        print(f"receipt {receipt_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
