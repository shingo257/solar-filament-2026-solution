"""Build self-contained Colab scripts for fold-1 detector mirror training.

The generated scripts preserve the executable cells of the validated v121/v134
notebooks, but replace Google Drive persistence with a self-contained payload +
Kaggle download + explicit artifact download pattern.  They train on folds 0+2
and evaluate/cache fold 1 only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPECS = {
    "yolo26": {
        "notebook": "solar_filament_v121b_yolo26_f0_colab.ipynb",
        "ultralytics": "8.4.118",
        "arm": "yolo26m",
        "run_root": "/content/runs/v121_yolo26_f1",
        "local_root": "/content/solar_v121b_f1",
        "manifest": "v121_yolo26_f1_manifest.json",
        "train_setup": "CFG.YOLO_MODEL = 'yolo26m-seg.pt'\nweights, dataset_stats = train_arm('yolo26m')",
        "cache_prefix": "yolo26",
        "yolo_root": "/content/solar_v121b_f1/yolo_datasets",
    },
    "sptal": {
        "notebook": "solar_filament_v134a_spine_small_tal_f0_colab.ipynb",
        "ultralytics": "8.4.120",
        "arm": "spine_small_tal",
        "run_root": "/content/runs/v134_spine_small_tal_f1",
        "local_root": "/content/solar_v134_spine_small_tal_f1",
        "manifest": "v134_spine_small_tal_f1_manifest.json",
        "train_setup": "weights, dataset_stats = train_arm('spine_small_tal')",
        "cache_prefix": "sptal_best",
        "yolo_root": None,
    },
}

BOOTSTRAP = r'''
# ---- self-contained bootstrap: payload, Kaggle data, exact preprocessing ----
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONTENT = Path("/content")
PAYLOAD_ZIP = CONTENT / "s7_payload.zip"
PAYLOAD = CONTENT / "s7_payload"
ARTIFACT_SEED = CONTENT / "s7_artifacts"
PREPROC_CACHE_BOOT = CONTENT / "preproc_cache"
DATA_BOOT = CONTENT / "data"


def boot_run(cmd):
    print("+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def pip_install():
    boot_run([
        sys.executable, "-m", "pip", "install", "-q",
        "ultralytics==__ULTRALYTICS__", "pycocotools", "opencv-python-headless", "kaggle", "pandas", "tqdm",
    ])


def unpack_payload():
    if not PAYLOAD_ZIP.exists():
        parts = sorted(CONTENT.glob("s7_payload.zip.part*"))
        if not parts:
            raise FileNotFoundError("s7 payload zip/chunks missing")
        with PAYLOAD_ZIP.open("wb") as out:
            for part in parts:
                print("reassembling", part, flush=True)
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out, length=1 << 22)
        for part in parts:
            part.unlink()
    if PAYLOAD.exists():
        shutil.rmtree(PAYLOAD)
    PAYLOAD.mkdir(parents=True)
    with zipfile.ZipFile(PAYLOAD_ZIP) as zf:
        zf.extractall(PAYLOAD)
    ARTIFACT_SEED.mkdir(parents=True, exist_ok=True)
    for name in ("grouped_folds.csv", "mediseg_edgeattnet_refiner_fold1_resume.pt"):
        shutil.copy2(PAYLOAD / "artifacts" / name, ARTIFACT_SEED / name)
    print("payload ready", flush=True)


def setup_kaggle():
    home = Path.home() / ".kaggle"
    home.mkdir(exist_ok=True)
    shutil.copy2(CONTENT / "kaggle.json", home / "kaggle.json")
    os.chmod(home / "kaggle.json", 0o600)


def download_competition_data():
    train = DATA_BOOT / "MAGFiLO_1.0_Kaggle_2026" / "train"
    if (train / "train_images").exists():
        return train
    DATA_BOOT.mkdir(exist_ok=True)
    kaggle_exe = shutil.which("kaggle")
    boot_run([kaggle_exe, "competitions", "download", "filament-segmentation-2026", "-p", DATA_BOOT])
    for zpath in sorted(DATA_BOOT.glob("*.zip")):
        print("extracting", zpath, flush=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(DATA_BOOT)
    if not (train / "train_images").exists():
        raise RuntimeError("competition train data missing")
    return train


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


def preprocess_all(raw_dir: Path):
    PREPROC_CACHE_BOOT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    for index, src in enumerate(files, 1):
        dst = PREPROC_CACHE_BOOT / src.name
        if not dst.exists():
            gray = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"cannot read {src}")
            cv2.imwrite(str(dst), solar_three_channel(gray), [cv2.IMWRITE_JPEG_QUALITY, 96])
        if index % 50 == 0 or index == len(files):
            print(f"preprocessed {index}/{len(files)}", flush=True)


def bootstrap():
    pip_install()
    global np, cv2
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    unpack_payload()
    setup_kaggle()
    train = download_competition_data()
    preprocess_all(train / "train_images")
    print("bootstrap complete", flush=True)


bootstrap()
'''

FINAL_CODE = r'''
# ---- fold-1 mirror training + hflip v140-schema cache generation ----
import pickle

OUTPUT_DIR = Path("/content/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

__TRAIN_SETUP__

best_out = OUTPUT_DIR / "__DET___fold1_best.pt"
shutil.copy2(weights, best_out)
weights_sha256 = file_sha256(best_out)


def infer_hflip(model, image):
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


def sq_box_cache(mask, context=1.65, minimum=96):
    h, w = mask.shape
    ys, xs = np.where(mask)
    if not len(xs):
        return 0, 0, w, h
    cx, cy = (xs.min() + xs.max() + 1) / 2.0, (ys.min() + ys.max() + 1) / 2.0
    side = min(max(int(math.ceil(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * context)), minimum), min(h, w))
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


def refine_batch_cache(refiner, image, masks):
    if not masks:
        return []
    boxes = [sq_box_cache(mask) for mask in masks]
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


refiner = MediSegEdgeAttUNet(3, 1, False).cuda().eval()
refiner_ckpt = torch.load(CFG.REFINER_CKPT, map_location="cuda", weights_only=False)
refiner.load_state_dict(refiner_ckpt.get("best_model") or refiner_ckpt["model"], strict=True)
del refiner_ckpt
model = YOLO(str(best_out))
cache_rows = []
for index, name in enumerate(valid_files, 1):
    image = cv2.imread(str(CFG.PREPROC_DIR / name), cv2.IMREAD_COLOR)
    conf, areas, masks = infer_hflip(model, image)
    refined = refine_batch_cache(refiner, image, masks)
    raw_rles = [mask_utils.encode(np.asfortranarray(mask.astype(np.uint8))) for mask in masks]
    refined_rles = [mask_utils.encode(np.asfortranarray(mask.astype(np.uint8))) for mask in refined]
    cache_rows.append((name, conf, areas, raw_rles, refined_rles))
    if index % 10 == 0 or index == len(valid_files):
        print(f"hflip cache inference {index}/{len(valid_files)} proposals={sum(len(r[1]) for r in cache_rows)}", flush=True)
del model, refiner
torch.cuda.empty_cache()

cache_name = f"__CACHE_PREFIX___f1_hflip_{weights_sha256[:12]}.pkl"
cache_sha_path = OUTPUT_DIR / cache_name
cache_payload = pickle.dumps(cache_rows)
cache_sha_path.write_bytes(cache_payload)
cache_fixed = OUTPUT_DIR / "__DET___f1_hflip_cache.pkl"
cache_fixed.write_bytes(cache_payload)
cache_sha256 = hashlib.sha256(cache_payload).hexdigest()
manifest = {
    "detector": "__DET__",
    "fold": 1,
    "train_folds": [0, 2],
    "arm": "__ARM__",
    "ultralytics": version("ultralytics"),
    "annotations_sha256": file_sha256(TRAIN_JSON),
    "folds_sha256": folds_sha256,
    "refiner_sha256": file_sha256(CFG.REFINER_CKPT),
    "weights": str(weights),
    "weights_sha256": weights_sha256,
    "dataset_stats": dataset_stats,
    "cache_file": cache_name,
    "cache_sha256": cache_sha256,
    "cache_rows": len(cache_rows),
    "cache_proposals": sum(len(row[1]) for row in cache_rows),
    "schema": "(name, conf float32 ndarray, areas list, raw_rles list, refined_rles list)",
    "view": "hflip masks mapped back to original image coordinates",
    "predict": {"imgsz": 1280, "conf": 0.08, "iou": 0.55, "agnostic_nms": True, "retina_masks": True, "min_area": 20},
    "runtime": RUNTIME_INFO,
}
manifest_path = OUTPUT_DIR / "__DET___fold1_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
print("ARTIFACT_READY " + json.dumps({"weights_sha256": weights_sha256, "cache_sha256": cache_sha256, "cache_file": cache_name}), flush=True)
print("fold1 detector mirror job complete", flush=True)
'''


def cell_sources(notebook: Path) -> dict[int, str]:
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    out = {}
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            out[index] = src
    return out


def replace_line(src: str, prefix: str, replacement: str) -> str:
    lines = src.splitlines()
    hits = [i for i, line in enumerate(lines) if line.strip().startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"expected one line starting {prefix!r}, got {len(hits)}")
    lines[hits[0]] = replacement
    return "\n".join(lines) + "\n"


def patch_cell1(src: str, spec: dict) -> str:
    lines = []
    for line in src.splitlines():
        if line.startswith("%pip") or "google.colab" in line or line.strip().startswith("drive.mount"):
            continue
        lines.append(line)
    src = "\n".join(lines) + "\n"
    src = replace_line(src, "FOLD =", "    FOLD = 1")
    src = replace_line(src, "TRAIN_FOLDS =", "    TRAIN_FOLDS = (0, 2)")
    src = replace_line(src, "DATA_CACHE =", '    DATA_CACHE = Path("/content/data")')
    src = replace_line(src, "ARTIFACT_ROOT =", '    ARTIFACT_ROOT = Path("/content/s7_artifacts")')
    src = replace_line(src, "RUNS_ROOT =", f'    RUNS_ROOT = Path("{spec["run_root"]}")')
    src = replace_line(src, "PREPROC_CACHE =", '    PREPROC_CACHE = Path("/content/preproc_cache")')
    src = replace_line(src, "LOCAL_ROOT =", f'    LOCAL_ROOT = Path("{spec["local_root"]}")')
    src = replace_line(src, "MANIFEST =", f'    MANIFEST = Path("/content/output/{spec["manifest"]}")')
    if "YOLO_ROOT =" in src:
        yolo_root = f'Path("{spec["yolo_root"]}")' if spec.get("yolo_root") else 'LOCAL_ROOT / "yolo_datasets"'
        src = replace_line(src, "YOLO_ROOT =", f"    YOLO_ROOT = {yolo_root}")
    if "CACHE_OUT_DIR =" in src:
        src = replace_line(src, "CACHE_OUT_DIR =", '    CACHE_OUT_DIR = Path("/content/output/caches")')
    src = src.replace('"前処理画像": CFG.PREPROC_CACHE, "prod YOLO": CFG.PROD_YOLO, "EdgeAtt refiner": CFG.REFINER_CKPT}',
                      '"前処理画像": CFG.PREPROC_CACHE, "EdgeAtt refiner": CFG.REFINER_CKPT}')
    if "prod YOLO" in src.split("required =", 1)[1].split("missing =", 1)[0]:
        raise ValueError("prod YOLO remains in required inputs")
    return src


def patch_yolo26_resume(src: str) -> str:
    """Add last.pt resume handling omitted from the v121 notebook cell."""
    start = src.index("def train_arm(arm):")
    end = len(src)
    original = src[start:end]
    if "resume" in original:
        raise ValueError("v121 train_arm already has resume logic")
    train_start = original.index("    YOLO(CFG.YOLO_MODEL).train(")
    train_end = original.index("\n    stats[\"train_minutes\"]", train_start)
    train_call = original[train_start:train_end]
    resumed = (
        original[:train_start]
        + "    if last_path.exists() and not done_path.exists():\n"
        + "        print(f\"{arm}: 中断 last.pt から resume {last_path}\")\n"
        + "        YOLO(str(last_path)).train(resume=True)\n"
        + "    else:\n"
        + "    " + train_call.replace("\n    ", "\n        ")
        + original[train_end:]
    )
    resumed = resumed.replace("    best_path, done_path = run_dir / \"weights\" / \"best.pt\", run_dir / \"TRAINING_COMPLETE\"",
                              "    best_path, last_path, done_path = run_dir / \"weights\" / \"best.pt\", run_dir / \"weights\" / \"last.pt\", run_dir / \"TRAINING_COMPLETE\"")
    if "last_path" not in resumed or "resume=True" not in resumed:
        raise ValueError("failed to patch yolo26 resume logic")
    return src[:start] + resumed + src[end:]


def build_script(det: str, out: Path) -> Path:
    spec = SPECS[det]
    cells = cell_sources(ROOT / spec["notebook"])
    parts = [
        "# Auto-generated by analysis/s7_fold1_detector_job_builder.py; do not edit directly.\n",
        BOOTSTRAP.replace("__ULTRALYTICS__", spec["ultralytics"]),
        patch_cell1(cells[1], spec),
        cells[2],
        patch_yolo26_resume(cells[3]) if det == "yolo26" else cells[3],
        cells[4],
        FINAL_CODE.replace("__TRAIN_SETUP__", spec["train_setup"])
        .replace("__DET__", det)
        .replace("__ARM__", spec["arm"])
        .replace("__CACHE_PREFIX__", spec["cache_prefix"]),
    ]
    script = "\n\n".join(part.rstrip() + "\n" for part in parts)
    compile(script, str(out), "exec")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det", choices=sorted(SPECS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = build_script(args.det, args.out)
    print(f"built {path} bytes={path.stat().st_size}")


if __name__ == "__main__":
    main()
