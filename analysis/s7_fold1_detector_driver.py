"""Local driver for fold-1 detector mirror training jobs on Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s7_fold1_detector_job_builder import build_script

COLAB = Path.home() / ".local" / "bin" / "colab.exe"
REPO = Path(__file__).resolve().parents[1]
V30 = Path("G:/マイドライブ/solar_filament_v30")
CACHE_OUT = V30 / "artifacts/v140_final_insurance/oof_caches"
ARTIFACT_OUT = V30 / "artifacts/fold1_detector_mirrors"
REFINER_F1 = Path("C:/work/solar_counterfactual/refiner_fold1_best_model.pt")

DETAILS = {
    "yolo26": {
        "session": "s7y26f1",
        "remote_last": "/content/runs/v121_yolo26_f1/yolo_yolo26m_fold1/weights/last.pt",
        "weight_dest": V30 / "runs/v121_yolo26_f1/yolo_yolo26m_fold1/weights/best.pt",
    },
    "sptal": {
        "session": "s7sptf1",
        "remote_last": "/content/runs/v134_spine_small_tal_f1/yolo_spine_small_tal_fold1/weights/last.pt",
        "weight_dest": V30 / "runs/v134_spine_small_tal/yolo_spine_small_tal_fold1/weights/best.pt",
    },
}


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
    if not REFINER_F1.exists():
        raise FileNotFoundError(REFINER_F1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(REPO / "data/grouped_folds_train.csv", "artifacts/grouped_folds.csv")
        zf.write(REFINER_F1, "artifacts/mediseg_edgeattnet_refiner_fold1_resume.pt")
    print(f"packaged {dest} bytes={dest.stat().st_size}", flush=True)


def upload_chunked(package: Path, session: str, chunk_bytes: int = 24 * 1024 * 1024, retries: int = 3, remote_prefix: str = "s7_payload.zip") -> None:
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
        remote = f"/content/{remote_prefix}.part{index:03d}"
        for attempt in range(1, retries + 1):
            proc = run([COLAB, "upload", path, remote, "-s", session], check=False, capture=True)
            if proc.returncode == 0:
                break
            print(f"chunk {index} upload attempt {attempt} failed: {(proc.stdout or '')[-500:]}", flush=True)
            if attempt == retries:
                raise RuntimeError(f"failed to upload chunk {index}")
        print(f"uploaded chunk {index + 1}/{len(chunks)}", flush=True)


def upload_checkpoint(path: Path, session: str, remote_last: str, staging: Path, det: str) -> str:
    expected = sha256_file(path)
    prefix = f"s7_{det}_last.pt"
    upload_chunked(path, session, remote_prefix=prefix)
    remote_parent = str(Path(remote_last).parent).replace("\\", "/")
    script = staging / f"s7_reassemble_{det}_last.py"
    script.write_text(
        "import hashlib, shutil\n"
        "from pathlib import Path\n"
        f"out = Path('{remote_last}')\n"
        f"out.parent.mkdir(parents=True, exist_ok=True)\n"
        f"parts = sorted(Path('/content').glob('{prefix}.part*'))\n"
        "assert parts, 'checkpoint chunks missing'\n"
        "h = hashlib.sha256()\n"
        "with out.open('wb') as dst:\n"
        "    for part in parts:\n"
        "        data = part.read_bytes()\n"
        "        h.update(data)\n"
        "        dst.write(data)\n"
        f"assert h.hexdigest() == '{expected}', h.hexdigest()\n"
        "for part in parts: part.unlink()\n"
        "print('checkpoint reassembled sha256', h.hexdigest(), 'bytes', out.stat().st_size)\n",
        encoding="utf-8",
    )
    run([COLAB, "exec", "-s", session, "-f", script])
    return expected


def checkpoint_monitor(session: str, remote_last: str, out_dir: Path, stop: threading.Event, interval: int) -> None:
    while not stop.wait(interval):
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            local = out_dir / "last.pt"
            proc = run([COLAB, "download", remote_last, local, "-s", session], check=False, capture=True)
            if proc.returncode == 0:
                print(f"checkpoint downloaded bytes={local.stat().st_size}", flush=True)
        except Exception as exc:
            print(f"checkpoint monitor warning: {exc}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--det", choices=sorted(DETAILS), required=True)
    parser.add_argument("--session", default=None)
    parser.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "H100", "A100"])
    parser.add_argument("--package", type=Path, default=None)
    parser.add_argument("--script", type=Path, default=None)
    parser.add_argument("--staging", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=1800)
    parser.add_argument("--reuse-session", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    args = parser.parse_args()
    detail = DETAILS[args.det]
    if args.package is None:
        args.package = Path(os.environ.get("TEMP", "/tmp")) / f"s7_payload_{args.det}.zip"
    session = args.session or detail["session"]
    staging = args.staging or Path(f"C:/work/solar_counterfactual/s7_{args.det}_downloads")
    staging.mkdir(parents=True, exist_ok=True)
    script = args.script or staging / f"s7_{args.det}_fold1_colab.py"
    build_script(args.det, script)
    package_payload(args.package)
    if not COLAB.exists():
        raise FileNotFoundError(f"colab CLI not found: {COLAB}")

    receipt = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "detector": args.det,
        "session": session,
        "gpu": args.gpu,
        "pre_usage": usage(),
    }
    print(receipt["pre_usage"], flush=True)
    stop_event = threading.Event()
    monitor = None
    session_ready = False
    rc = 1
    try:
        if not args.reuse_session:
            run([COLAB, "new", "-s", session, "--gpu", args.gpu])
        session_ready = True
        upload_chunked(args.package, session)
        run([COLAB, "upload", Path.home() / ".kaggle" / "kaggle.json", "/content/kaggle.json", "-s", session])
        if args.resume_checkpoint is not None:
            receipt["resume_checkpoint"] = str(args.resume_checkpoint)
            receipt["resume_checkpoint_sha256"] = upload_checkpoint(
                args.resume_checkpoint, session, detail["remote_last"], staging, args.det
            )
        monitor = threading.Thread(
            target=checkpoint_monitor,
            args=(session, detail["remote_last"], staging / "periodic_checkpoints", stop_event, args.checkpoint_interval),
            daemon=True,
        )
        monitor.start()
        started = time.time()
        proc = run([COLAB, "exec", "-s", session, "-f", script, "--timeout", "0"], check=False)
        rc = proc.returncode
        receipt["exec_returncode"] = rc
        receipt["exec_hours"] = (time.time() - started) / 3600
        if rc == 0:
            manifest_local = staging / f"{args.det}_fold1_manifest.json"
            weight_local = staging / f"{args.det}_fold1_best.pt"
            cache_local = staging / f"{args.det}_f1_hflip_cache.pkl"
            run([COLAB, "download", f"/content/output/{args.det}_fold1_manifest.json", manifest_local, "-s", session])
            manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
            run([COLAB, "download", f"/content/output/{args.det}_fold1_best.pt", weight_local, "-s", session])
            run([COLAB, "download", f"/content/output/{args.det}_f1_hflip_cache.pkl", cache_local, "-s", session])
            weight_sha = sha256_file(weight_local)
            cache_sha = sha256_file(cache_local)
            if weight_sha != manifest["weights_sha256"] or cache_sha != manifest["cache_sha256"]:
                raise RuntimeError(f"downloaded artifact hash mismatch: weight={weight_sha} cache={cache_sha}")
            CACHE_OUT.mkdir(parents=True, exist_ok=True)
            ARTIFACT_OUT.mkdir(parents=True, exist_ok=True)
            cache_dest = CACHE_OUT / manifest["cache_file"]
            shutil.copy2(cache_local, cache_dest)
            weight_dest = detail["weight_dest"]
            weight_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(weight_local, weight_dest)
            manifest_dest = ARTIFACT_OUT / manifest_local.name
            shutil.copy2(manifest_local, manifest_dest)
            receipt.update({
                "cache_dest": str(cache_dest),
                "cache_sha256": cache_sha,
                "weight_dest": str(weight_dest),
                "weight_sha256": weight_sha,
                "manifest_dest": str(manifest_dest),
                "cache_file": manifest["cache_file"],
                "cache_rows": manifest["cache_rows"],
                "cache_proposals": manifest["cache_proposals"],
            })
    finally:
        stop_event.set()
        receipt["post_usage_before_stop"] = usage()
        print(receipt["post_usage_before_stop"], flush=True)
        if session_ready:
            run([COLAB, "stop", "-s", session], check=False)
        receipt["post_usage_after_stop"] = usage()
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        ARTIFACT_OUT.mkdir(parents=True, exist_ok=True)
        receipt_path = ARTIFACT_OUT / f"{args.det}_fold1_colab_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        print(f"receipt {receipt_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
