"""Bootstrap and execute the S1 probability-map campaign on a Colab VM.

Expected uploads before execution: /content/solar_repo.zip and /content/kaggle.json.
The script keeps the Python kernel busy for the whole run so the VM is not
reclaimed as an idle kernel while child training processes are active.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT = Path("/content")
REPO_ZIP = ROOT / "solar_repo.zip"
REPO = ROOT / "solar_repo"
DATA = ROOT / "data"
OUT = ROOT / "s1_output"
WORK = ROOT / "s1_work"


def run(cmd, **kw):
    print("+ " + " ".join(map(str, cmd)), flush=True)
    proc = subprocess.Popen(
        list(map(str, cmd)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **kw,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def pip_install():
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "segmentation-models-pytorch==0.6.0",
        "timm==1.0.30",
        "opencv-python-headless",
        "pycocotools",
        "pandas",
        "scipy",
        "scikit-image",
        "kaggle",
    ])


def unpack_repo():
    if REPO.exists():
        shutil.rmtree(REPO)
    REPO.mkdir(parents=True)
    with zipfile.ZipFile(REPO_ZIP) as zf:
        zf.extractall(REPO)
    print("repo files", len(list(REPO.rglob("*"))), flush=True)


def setup_kaggle():
    home = Path.home() / ".kaggle"
    home.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "kaggle.json", home / "kaggle.json")
    os.chmod(home / "kaggle.json", 0o600)


def download_data():
    train = DATA / "MAGFiLO_1.0_Kaggle_2026" / "train"
    if (train / "train_images").exists() and (train / "MAGFiLO_1.0_Annotations_kaggle2026_train.json").exists():
        print("competition data already present", flush=True)
        return train
    DATA.mkdir(exist_ok=True)
    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        raise RuntimeError("kaggle console script not found after pip install")
    run([kaggle_exe, "competitions", "download", "filament-segmentation-2026", "-p", DATA])
    for zpath in sorted(DATA.glob("*.zip")):
        print("extracting", zpath, flush=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(DATA)
    if not (train / "train_images").exists():
        raise RuntimeError(f"training data not found under {train}; contents={list(DATA.iterdir())}")
    return train


def archive_output() -> Path:
    tar_path = ROOT / "s1_output.tar"
    if tar_path.exists():
        tar_path.unlink()
    print("archiving output", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        tf.add(OUT, arcname="s1_output")
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    rec = {"path": str(tar_path), "bytes": tar_path.stat().st_size, "sha256": h.hexdigest(), "created": time.time()}
    (ROOT / "s1_output_tar.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("ARTIFACT_READY " + json.dumps(rec), flush=True)
    return tar_path


def main():
    t0 = time.time()
    print("bootstrap start", flush=True)
    print("python", sys.version, flush=True)
    pip_install()
    unpack_repo()
    setup_kaggle()
    train = download_data()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        sys.executable,
        str(REPO / "analysis" / "s1_probmap_runner.py"),
        "all",
        "--data-root", str(train),
        "--fold-csv", str(REPO / "data" / "grouped_folds_train.csv"),
        "--work-root", str(WORK),
        "--out-root", str(OUT),
        "--folds", "0", "2",
    ]
    run(cmd, env=env)
    archive_output()
    print(f"bootstrap complete elapsed={(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
