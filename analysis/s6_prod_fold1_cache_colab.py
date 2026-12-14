"""Build the honest fold-1 prod detector hflip OOF cache on Colab.

The Colab CLI runtime cannot mount Google Drive headlessly, so this script uses
only uploaded artifacts plus the public Kaggle competition archive.  It first
validates the horizontal-flip inference path against the existing fold-0 v140
cache, then writes the fold-1 cache and a small manifest in the same tuple
schema as ``v140_final_insurance/oof_caches``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path("/content")
REPO_ZIP = ROOT / "solar_repo_s6.zip"
REPO = ROOT / "solar_repo"
DATA = ROOT / "data"
LOCAL_PREPROC = ROOT / "s6_preprocessed"
OUT_PKL = ROOT / "prod_f1_hflip_cache.pkl"
OUT_MANIFEST = ROOT / "prod_f1_cache_manifest.json"


def run(cmd, **kw):
    print("+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def pip_install():
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "ultralytics==8.4.120",
        "opencv-python-headless",
        "pycocotools",
        "kaggle",
    ])


def unpack_repo():
    if not REPO_ZIP.exists():
        parts = sorted(ROOT.glob("solar_repo_s6.zip.part*"))
        if not parts:
            raise FileNotFoundError("neither solar_repo_s6.zip nor upload chunks are present")
        with REPO_ZIP.open("wb") as out:
            for part in parts:
                print("reassembling", part, flush=True)
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out, length=1 << 22)
        for part in parts:
            part.unlink()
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
    if (train / "train_images").exists():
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
        raise RuntimeError(f"training data not found under {train}")
    return train


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fold_files(csv_path: Path, fold: int) -> list[str]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return sorted(row["file_name"] for row in csv.DictReader(fh) if int(row["fold"]) == fold)


def robust_uint8(array, mask=None, low=0.5, high=99.5):
    values = array[mask] if mask is not None and mask.any() else array.reshape(-1)
    lo, hi = np.percentile(values, [low, high])
    return np.clip((array - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)


def solar_three_channel(gray):
    gray = gray.astype(np.float32)
    disk = gray > max(4.0, np.percentile(gray, 8))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=80, sigmaY=80)
    flattened = gray / np.maximum(background, 1.0)
    flat_u8 = robust_uint8(flattened, disk, 1.0, 99.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16)).apply(flat_u8)
    raw_u8 = robust_uint8(gray, disk, 0.5, 99.5)
    dark_detail = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, np.ones((31, 31), np.uint8))
    dark_detail = robust_uint8(dark_detail, disk, 0.0, 99.5)
    out = np.dstack([raw_u8, clahe, dark_detail])
    out[~disk] = 0
    return out


def prepare_image(name: str, raw_dir: Path):
    dst = LOCAL_PREPROC / name
    if not dst.exists():
        gray = cv2.imread(str(raw_dir / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(raw_dir / name)
        cv2.imwrite(str(dst), solar_three_channel(gray), [cv2.IMWRITE_JPEG_QUALITY, 96])
    image = cv2.imread(str(dst), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot decode preprocessed image {dst}")
    return image


def infer_hflip(model, image):
    """Infer on the horizontally flipped view and map masks back to image coordinates."""
    src = cv2.flip(image, 1)
    result = model.predict(
        src, imgsz=1280, conf=0.08, iou=0.55, agnostic_nms=True,
        retina_masks=True, verbose=False,
    )[0]
    h, w = result.orig_shape
    masks = []
    if result.masks is not None:
        for data in result.masks.data.detach().cpu().numpy():
            mask = (cv2.resize(data, (w, h), interpolation=cv2.INTER_LINEAR) if data.shape != (h, w) else data) >= 0.5
            masks.append(np.fliplr(mask).copy())
    conf = result.boxes.conf.detach().cpu().numpy().astype(np.float32) if result.boxes is not None else np.zeros(0, np.float32)
    keep = [i for i, mask in enumerate(masks) if float(mask.sum()) >= 20.0]
    masks = [masks[i] for i in keep]
    conf = conf[keep] if keep else np.zeros(0, np.float32)
    areas = [float(mask.sum()) for mask in masks]
    return conf, areas, masks


def encode_masks(masks):
    return [mask_utils.encode(np.asfortranarray(mask.astype(np.uint8))) for mask in masks]


def mask_iou(a, b) -> float:
    union = float(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def symmetric_best_iou(masks_a, masks_b) -> float:
    if not masks_a and not masks_b:
        return 1.0
    if not masks_a or not masks_b:
        return 0.0
    forward = [max(mask_iou(a, b) for b in masks_b) for a in masks_a]
    backward = [max(mask_iou(b, a) for a in masks_a) for b in masks_b]
    return float((sum(forward) / len(forward) + sum(backward) / len(backward)) / 2.0)


def validate_against_fold0(model, files, raw_dir: Path) -> dict:
    reference_rows = pickle.loads((REPO / "reference" / "prod_f0_hflip.pkl").read_bytes())
    reference = {row[0]: row for row in reference_rows}
    rows = []
    for index, name in enumerate(files, 1):
        image = prepare_image(name, raw_dir)
        conf, areas, masks = infer_hflip(model, image)
        row = reference[name]
        ref_masks = [mask_utils.decode(rle).astype(bool) for rle in row[3]]
        ref_conf = np.asarray(row[1], dtype=np.float32)
        count = min(len(conf), len(ref_conf))
        conf_mae = float(np.abs(conf[:count] - ref_conf[:count]).mean()) if count else None
        rows.append({
            "file": name,
            "generated_count": len(conf),
            "reference_count": len(ref_conf),
            "count_ratio": min(len(conf), len(ref_conf)) / max(len(conf), len(ref_conf), 1),
            "conf_mae_prefix": conf_mae,
            "symmetric_best_iou": symmetric_best_iou(masks, ref_masks),
        })
        print(f"selftest {index}/{len(files)} {name}: rows={rows[-1]}", flush=True)
    summary = {
        "n_files": len(rows),
        "mean_count_ratio": float(np.mean([row["count_ratio"] for row in rows])),
        "mean_symmetric_best_iou": float(np.mean([row["symmetric_best_iou"] for row in rows])),
        "mean_conf_mae_prefix": float(np.mean([row["conf_mae_prefix"] for row in rows if row["conf_mae_prefix"] is not None])),
        "rows": rows,
    }
    print("SELFTEST_SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "rows"}, sort_keys=True), flush=True)
    if summary["mean_count_ratio"] < 0.75 or summary["mean_symmetric_best_iou"] < 0.55:
        raise RuntimeError(f"hflip self-test failed: {summary}")
    return summary


def sq_box(mask, context=1.65, minimum=96):
    h, w = mask.shape
    ys, xs = np.where(mask)
    if not len(xs):
        return 0, 0, w, h
    cx, cy = (xs.min() + xs.max() + 1) / 2.0, (ys.min() + ys.max() + 1) / 2.0
    side = min(max(int(np.ceil(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * context)), minimum), min(h, w))
    x0, y0 = round(cx - side / 2.0), round(cy - side / 2.0)
    x1, y1 = x0 + side, y0 + side
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > w:
        x0 -= x1 - w
        x1 = w
    if y1 > h:
        y0 -= y1 - h
        y1 = h
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def refine_batch(refiner, image, masks):
    if not masks:
        return []
    boxes = [sq_box(mask) for mask in masks]
    crops = np.stack([
        cv2.resize(image[y0:y1, x0:x1], (320, 320), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
        for x0, y0, x1, y1 in boxes
    ], 0)
    tensor = torch.from_numpy(crops).float().cuda() / 255.0
    outputs = []
    with torch.no_grad():
        for start in range(0, len(tensor), 32):
            outputs.append(torch.sigmoid(refiner(tensor[start:start + 32])).squeeze(1).cpu().numpy())
    probabilities = np.concatenate(outputs, 0)
    refined = []
    for mask, (x0, y0, x1, y1), probability in zip(masks, boxes, probabilities):
        patch = cv2.resize(probability, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) >= 0.45
        full = np.zeros_like(mask, dtype=bool)
        full[y0:y1, x0:x1] = patch
        refined.append(full & mask)
    return refined


def main():
    started = time.time()
    print("s6 prod fold1 cache bootstrap start", flush=True)
    pip_install()

    global np, cv2, torch, mask_utils, YOLO
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    from pycocotools import mask as mask_utils  # noqa: E402
    from ultralytics import YOLO  # noqa: E402

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for detector/refiner inference")

    unpack_repo()
    sys.path.insert(0, str(REPO))
    from solar_filament.models.mediseg_models import MediSegEdgeAttUNet  # noqa: E402

    setup_kaggle()
    train = download_data()
    raw_dir = train / "train_images"
    LOCAL_PREPROC.mkdir(parents=True, exist_ok=True)

    fold_csv = REPO / "data" / "grouped_folds_train.csv"
    fold0_files = fold_files(fold_csv, 0)[:10]
    fold1_files = fold_files(fold_csv, 1)
    print(f"selftest fold0 files={len(fold0_files)} target fold1 files={len(fold1_files)}", flush=True)

    model0 = YOLO(str(REPO / "weights" / "yolo_fold0_best.pt"))
    selftest = validate_against_fold0(model0, fold0_files, raw_dir)
    del model0
    torch.cuda.empty_cache()

    refiner = MediSegEdgeAttUNet(3, 1, False).cuda().eval()
    refiner_ckpt = torch.load(REPO / "weights" / "refiner_fold1_best_model.pt", map_location="cuda", weights_only=False)
    refiner.load_state_dict(refiner_ckpt.get("best_model") or refiner_ckpt["model"], strict=True)
    del refiner_ckpt

    yolo_path = REPO / "weights" / "yolo_fold1_best.pt"
    yolo_sha = sha256_file(yolo_path)
    model1 = YOLO(str(yolo_path))
    rows = []
    for index, name in enumerate(fold1_files, 1):
        image = prepare_image(name, raw_dir)
        conf, areas, masks = infer_hflip(model1, image)
        refined = refine_batch(refiner, image, masks)
        raw_rles = encode_masks(masks)
        refined_rles = encode_masks(refined)
        rows.append((name, conf, areas, raw_rles, refined_rles))
        if index % 10 == 0 or index == len(fold1_files):
            print(f"fold1 prod hflip inference {index}/{len(fold1_files)} proposals={sum(len(r[1]) for r in rows)}", flush=True)
    del model1, refiner
    torch.cuda.empty_cache()

    OUT_PKL.write_bytes(pickle.dumps(rows))
    out_sha = sha256_file(OUT_PKL)
    final_name = f"prod_f1_hflip_{yolo_sha[:12]}.pkl"
    final_path = ROOT / final_name
    shutil.copy2(OUT_PKL, final_path)
    manifest = {
        "cache_file": final_name,
        "cache_bytes": final_path.stat().st_size,
        "cache_sha256": out_sha,
        "yolo_weight": "yolo_fold1_best.pt",
        "yolo_weight_sha256": yolo_sha,
        "refiner_weight": "refiner_fold1_best_model.pt",
        "refiner_weight_sha256": sha256_file(REPO / "weights" / "refiner_fold1_best_model.pt"),
        "view": "hflip masks mapped back to original image coordinates",
        "predict": {"imgsz": 1280, "conf": 0.08, "iou": 0.55, "agnostic_nms": True, "retina_masks": True, "min_area": 20},
        "refine": {"crop_size": 320, "crop_context": 1.65, "minimum": 96, "threshold": 0.45, "batch": 32},
        "schema": "(name, conf float32 ndarray, areas list, raw_rles list, refined_rles list)",
        "fold": 1,
        "n_images": len(rows),
        "n_proposals": sum(len(row[1]) for row in rows),
        "selftest_fold0": selftest,
        "elapsed_sec": time.time() - started,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print("ARTIFACT_READY " + json.dumps({"path": str(final_path), "bytes": final_path.stat().st_size, "sha256": out_sha}), flush=True)
    print(f"s6 prod fold1 cache complete elapsed={(time.time()-started)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
