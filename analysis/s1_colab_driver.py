"""Local driver for running the S1 pipeline on Google Colab.

Packages only the code needed by the remote runner, uploads it with the user's
Kaggle credential, executes the bootstrap, periodically pulls training
checkpoints while the long job is active, downloads the final tar artifact, and
stops the runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

COLAB = Path.home() / ".local" / "bin" / "colab.exe"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("G:/マイドライブ/solar_filament_v30/artifacts/s1_probmap")


def run(cmd, *, check=True, capture=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(
        list(map(str, cmd)),
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def usage() -> str:
    try:
        p = run([COLAB, "usage"], capture=True, check=False)
        return (p.stdout or "").strip()
    except Exception as exc:
        return f"usage unavailable: {exc}"


def package_repo(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted((REPO / "solar_filament").rglob("*.py")):
            zf.write(path, path.relative_to(REPO))
        for rel in [
            "analysis/s1_probmap_runner.py",
            "analysis/s1_colab_bootstrap.py",
            "data/grouped_folds_train.csv",
        ]:
            zf.write(REPO / rel, rel)
    print(f"packaged {dest} bytes={dest.stat().st_size}", flush=True)


def download_checkpoint_once(session: str, out_root: Path) -> None:
    ckpt_root = out_root / "periodic_checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    for fold in (0, 2):
        remote = f"/content/s1_output/fold{fold}/ckpt.pt"
        local = ckpt_root / f"fold{fold}_ckpt.pt"
        p = run([COLAB, "download", remote, local, "-s", session], check=False, capture=True)
        if p.returncode == 0:
            print(f"checkpoint downloaded fold{fold} bytes={local.stat().st_size}", flush=True)


def checkpoint_monitor(session: str, out_root: Path, stop: threading.Event, interval: int) -> None:
    while not stop.wait(interval):
        try:
            download_checkpoint_once(session, out_root)
        except Exception as exc:
            print(f"checkpoint monitor warning: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="s1probmap")
    ap.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "H100", "A100"])
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--package", type=Path, default=Path(os.environ.get("TEMP", "/tmp")) / "solar_repo_s1.zip")
    ap.add_argument("--checkpoint-interval", type=int, default=1800)
    ap.add_argument("--reuse-session", action="store_true")
    args = ap.parse_args()
    if not COLAB.exists():
        raise FileNotFoundError(f"colab CLI not found: {COLAB}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    package_repo(args.package)
    receipt = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "session": args.session,
        "gpu": args.gpu,
        "pre_usage": usage(),
    }
    print(receipt["pre_usage"], flush=True)
    stop_event = threading.Event()
    monitor = None
    rc = 1
    session_ready = False
    try:
        if not args.reuse_session:
            run([COLAB, "new", "-s", args.session, "--gpu", args.gpu])
        session_ready = True
        run([COLAB, "upload", args.package, "/content/solar_repo.zip", "-s", args.session])
        run([COLAB, "upload", Path.home() / ".kaggle" / "kaggle.json", "/content/kaggle.json", "-s", args.session])
        monitor = threading.Thread(
            target=checkpoint_monitor,
            args=(args.session, args.out_root, stop_event, args.checkpoint_interval),
            daemon=True,
        )
        monitor.start()
        t0 = time.time()
        p = run(
            [
                COLAB,
                "exec",
                "-s",
                args.session,
                "-f",
                REPO / "analysis" / "s1_colab_bootstrap.py",
                "--timeout",
                "0",
            ],
            check=False,
        )
        rc = p.returncode
        receipt["bootstrap_returncode"] = rc
        receipt["bootstrap_hours"] = (time.time() - t0) / 3600
        if rc == 0:
            tar_local = args.out_root / "s1_output.tar"
            meta_local = args.out_root / "s1_output_tar.json"
            meta_dl = run(
                [COLAB, "download", "/content/s1_output_tar.json", meta_local, "-s", args.session],
                check=False,
                capture=True,
            )
            if meta_dl.returncode != 0 or not meta_local.exists():
                receipt["artifact_error"] = (meta_dl.stdout or "")[-2000:]
                raise RuntimeError("bootstrap ended without s1_output_tar.json; treating run as failed")
            run([COLAB, "download", "/content/s1_output.tar", tar_local, "-s", args.session])
            receipt["artifact_local"] = str(tar_local)
            receipt["artifact_bytes"] = tar_local.stat().st_size
    finally:
        stop_event.set()
        receipt["post_usage_before_stop"] = usage()
        print(receipt["post_usage_before_stop"], flush=True)
        if session_ready:
            run([COLAB, "stop", "-s", args.session], check=False)
        receipt["post_usage_after_stop"] = usage()
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt_path = args.out_root / "s1_colab_run_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        print(f"receipt {receipt_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
