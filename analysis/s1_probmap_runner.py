"""S1 two-head foreground/spine probability-map pipeline.

This runner is intentionally self-contained enough to execute on a fresh Colab
VM after the repository zip is unpacked. The expensive stages write explicit
state files so interrupted sessions can be inspected or resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools.coco import COCO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solar_filament.metrics.metrics_official import PanopticQuality
from solar_filament.pipeline.probmap import (
    D4_VIEW_NAMES,
    IMAGE_SIZE,
    compressed_npz_bytes,
    disk_stats,
    fixed_threshold_instances,
    normalize,
    quantized_soft_targets,
    rasterize_annotation_record,
)

FOLD_SHA256 = "febb3f67237a058fa8a71f188fac262035048b55d860c0e4509514877f6af67e"
CACHE_VERSION = "s1-cache-v1"
MODEL_VERSION = "s1-convnexttiny-unet-v1"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def load_inputs(data_root: Path, fold_csv: Path):
    annotations = data_root / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    image_dir = data_root / "train_images"
    if not annotations.exists():
        raise FileNotFoundError(f"missing annotations: {annotations}")
    if not image_dir.exists():
        raise FileNotFoundError(f"missing train_images: {image_dir}")
    actual = sha256_file(fold_csv)
    if actual != FOLD_SHA256:
        raise RuntimeError(f"wrong fold csv sha256: {actual}; expected {FOLD_SHA256}")
    coco = COCO(str(annotations))
    folds = pd.read_csv(fold_csv)
    file_col = "file_name" if "file_name" in folds.columns else "filename"
    fold_map = dict(zip(folds[file_col].astype(str), folds["fold"].astype(int)))
    return coco, image_dir, fold_map


def build_observations(coco: COCO, fold_map: dict[str, int]) -> list[dict]:
    """Build one observation per physical photo, with annotator-record annotations.

    The competition COCO file represents annotator records as separate ``images``
    entries sharing one ``file_name``. Their string ids are the annotator record
    ids; there is no numeric ``annotator`` field.
    """
    by_record: dict[str, list[dict]] = {}
    for ann in coco.loadAnns(coco.getAnnIds()):
        by_record.setdefault(str(ann["image_id"]), []).append(ann)
    by_file: dict[str, list[dict]] = {}
    for info in coco.loadImgs(coco.getImgIds()):
        by_file.setdefault(str(info["file_name"]), []).append(info)
    observations = []
    for file_name in sorted(by_file):
        if file_name not in fold_map:
            raise RuntimeError(f"{file_name} absent from fold csv")
        record_ids = sorted(str(info["id"]) for info in by_file[file_name])
        observations.append(
            {
                "image_id": record_ids[0],
                "annotator_image_ids": record_ids,
                "file_name": file_name,
                "stem": Path(file_name).stem,
                "fold": int(fold_map[file_name]),
                "records": [by_record.get(record_id, []) for record_id in record_ids],
            }
        )
    return observations


def cache_paths(work_root: Path) -> dict[str, Path]:
    root = work_root / "train_cache"
    return {
        "root": root,
        "img": root / "train_img.npy",
        "soft": root / "train_soft.npy",
        "spine": root / "train_spine.npy",
        "meta": root / "meta.json",
        "manifest": root / "cache_manifest.json",
    }


def imread_gray(path: Path) -> np.ndarray | None:
    """Unicode-path-safe grayscale image read (Windows cv2.imread is not)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def build_one(job):
    idx, image_path, records = job
    img = imread_gray(image_path)
    if img is None:
        raise RuntimeError(f"failed to read {image_path}")
    if img.shape != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    soft, spine = quantized_soft_targets(records, IMAGE_SIZE, IMAGE_SIZE)
    mean, std, threshold = disk_stats(img)
    return idx, img, soft, spine, mean, std, threshold


def prepare_cache(args) -> None:
    data_root = Path(args.data_root)
    work_root = Path(args.work_root)
    coco, image_dir, fold_map = load_inputs(data_root, Path(args.fold_csv))
    observations = build_observations(coco, fold_map)
    if args.limit:
        observations = observations[: args.limit]
    n = len(observations)
    paths = cache_paths(work_root)
    paths["root"].mkdir(parents=True, exist_ok=True)
    expected = {"n": n, "version": CACHE_VERSION, "fold_sha256": FOLD_SHA256}
    if paths["manifest"].exists():
        prior = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        if prior == expected and all(paths[k].exists() for k in ("img", "soft", "spine", "meta")):
            print(f"cache ready n={n}", flush=True)
            return
        raise RuntimeError(f"cache manifest mismatch; remove {paths['root']} and rebuild")

    shape = (n, IMAGE_SIZE, IMAGE_SIZE)
    img_mm = np.lib.format.open_memmap(paths["img"], mode="w+", dtype=np.uint8, shape=shape)
    soft_mm = np.lib.format.open_memmap(paths["soft"], mode="w+", dtype=np.uint8, shape=shape)
    spine_mm = np.lib.format.open_memmap(paths["spine"], mode="w+", dtype=np.uint8, shape=shape)
    jobs = [
        (i, image_dir / obs["file_name"], obs["records"])
        for i, obs in enumerate(observations)
    ]
    meta = [None] * n
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.cache_workers) as ex:
        for done, (idx, img, soft, spine, mean, std, threshold) in enumerate(
            ex.map(build_one, jobs, chunksize=1), 1
        ):
            img_mm[idx] = img
            soft_mm[idx] = soft
            spine_mm[idx] = spine
            obs = observations[idx]
            meta[idx] = {
                "index": idx,
                "image_id": obs["image_id"],
                "annotator_image_ids": obs["annotator_image_ids"],
                "file_name": obs["file_name"],
                "stem": obs["stem"],
                "fold": obs["fold"],
                "disk_mean": mean,
                "disk_std": std,
                "disk_threshold": threshold,
            }
            if done % 25 == 0 or done == n:
                print(f"cache {done}/{n} elapsed={time.time()-t0:.1f}s", flush=True)
    img_mm.flush(); soft_mm.flush(); spine_mm.flush()
    centers = {}
    for idx, obs in enumerate(observations):
        values = []
        for record in obs["records"]:
            for ann in record:
                bbox = ann.get("bbox", [])
                if isinstance(bbox, str):
                    bbox = json.loads(bbox)
                if len(bbox) >= 4:
                    x, y, w, h = bbox[:4]
                    values.append((float(x + w / 2), float(y + h / 2)))
        centers[str(idx)] = values
    write_json(paths["root"] / "centers.json", centers)
    write_json(paths["meta"], {"items": meta})
    write_json(paths["manifest"], expected)
    print(f"cache complete n={n} bytes={(paths['img'].stat().st_size*3)/1e9:.2f}GB", flush=True)


def torch_modules():
    import torch
    import torch.nn.functional as F
    return torch, F, None


class CropDataset:
    """Winner-style random 512 px crops around filament centers."""

    def __init__(self, work_root: Path, fold: int, batch_size: int, steps: int, seed: int, sample_offset: int = 0):
        paths = cache_paths(work_root)
        self.paths = paths
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))["items"]
        self.meta = meta
        self.idx = [m["index"] for m in meta if m["fold"] != 4 and m["fold"] != fold]
        if not self.idx:
            raise RuntimeError(f"no training images for fold {fold}")
        raw_centers = json.loads((paths["root"] / "centers.json").read_text(encoding="utf-8"))
        self.centers = [(i, c) for i in self.idx for c in raw_centers.get(str(i), [])]
        self.length = steps * batch_size
        self.seed = seed
        self.sample_offset = sample_offset
        self.mm = None

    def __len__(self):
        return self.length

    def _open(self):
        self.mm = {
            k: np.load(self.paths[k], mmap_mode="r")
            for k in ("img", "soft", "spine")
        }

    def __getitem__(self, k: int):
        torch, _, _ = torch_modules()
        if self.mm is None:
            self._open()
        rng = np.random.default_rng((self.seed, self.sample_offset + k))
        crop = 512
        if self.centers and rng.random() < 0.6:
            idx, (cx, cy) = self.centers[int(rng.integers(len(self.centers)))]
            cx += rng.normal(0, crop * 0.15)
            cy += rng.normal(0, crop * 0.15)
        else:
            idx = self.idx[int(rng.integers(len(self.idx)))]
            r = 965 * np.sqrt(rng.random())
            theta = rng.random() * 2 * np.pi
            cx, cy = 1024 + r * np.cos(theta), 1024 + r * np.sin(theta)
        angle = rng.uniform(0, 360) if rng.random() < 0.5 else 90 * rng.integers(4)
        scale = rng.uniform(0.9, 1.1)
        half = int(crop * 0.75 / scale) + 4
        x0 = min(max(int(round(cx)) - half, 0), IMAGE_SIZE - 2 * half)
        y0 = min(max(int(round(cy)) - half, 0), IMAGE_SIZE - 2 * half)
        sl = (idx, slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
        img, soft, spine = (np.asarray(self.mm[k][sl]) for k in ("img", "soft", "spine"))
        mat = cv2.getRotationMatrix2D((half, half), float(angle), float(scale))
        mat[:, 2] += crop / 2 - half

        def warp(a):
            return cv2.warpAffine(a, mat, (crop, crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        img, soft, spine = warp(img), warp(soft), warp(spine)
        if rng.random() < 0.5:
            img, soft, spine = img[:, ::-1], soft[:, ::-1], spine[:, ::-1]
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 1.2)))
        if rng.random() < 0.3:
            quality = int(rng.integers(60, 96))
            ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        m = self.meta[idx]
        x = normalize(img, m["disk_mean"], m["disk_std"])
        x = x * rng.uniform(0.85, 1.15) + rng.uniform(-0.15, 0.15)
        y = np.stack([soft, spine]).astype(np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(x[None])), torch.from_numpy(np.ascontiguousarray(y))


class EMA:
    def __init__(self, model, decay=0.999):
        import copy
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    def to(self, device):
        self.module.to(device)
        return self

    def update(self, model):
        with torch_no_grad():
            for ep, p in zip(self.module.parameters(), model.parameters()):
                ep.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            for eb, b in zip(self.module.buffers(), model.buffers()):
                eb.copy_(b)


def torch_no_grad():
    torch, _, _ = torch_modules()
    return torch.no_grad()


def build_model(device, encoder_weights="imagenet"):
    torch, _, _ = torch_modules()
    import segmentation_models_pytorch as smp
    model = smp.Unet(
        encoder_name="tu-convnext_tiny",
        encoder_weights=encoder_weights,
        in_channels=1,
        classes=2,
        decoder_channels=(256, 128, 64, 32, 16),
    ).to(device)
    return model.to(memory_format=torch.channels_last)


def save_training_checkpoint(path: Path, model, ema, opt, step: int, args) -> None:
    torch, _, _ = torch_modules()
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.module.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "args": vars(args),
        },
        tmp,
    )
    os.replace(tmp, path)


def dice_loss(logit, target):
    torch, _, _ = torch_modules()
    prob = torch.sigmoid(logit)
    inter = (prob * target).sum((1, 2))
    den = (prob + target).sum((1, 2))
    return (1 - (2 * inter + 1) / (den + 1)).mean()


def train(args) -> None:
    torch, F, _ = torch_modules()
    seed = 1234 + int(args.fold)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    work_root = Path(args.work_root)
    out_dir = Path(args.out_root) / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "args.json", {**vars(args), "model_version": MODEL_VERSION, "started": now()})
    ckpt_path = out_dir / "ckpt.pt"
    start_step = 0
    model = build_model(device)
    ema = EMA(model).to(device)
    enc, dec = [], []
    for name, p in model.named_parameters():
        (enc if name.startswith("encoder.") else dec).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": enc, "lr": args.lr_enc},
            {"params": dec, "lr": args.lr_dec},
        ],
        weight_decay=1e-2,
    )
    if ckpt_path.exists() and args.resume:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print(f"resumed step={start_step}", flush=True)
    dataset = CropDataset(work_root, args.fold, args.batch_size, args.steps, seed, start_step * args.batch_size)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    log_path = out_dir / "train_log.jsonl"
    t0 = time.time()
    data_iter = iter(loader)
    for step in range(start_step + 1, args.steps + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        if step < args.warmup:
            factor = step / args.warmup
        else:
            factor = 0.01 + 0.99 * 0.5 * (
                1 + np.cos(np.pi * (step - args.warmup) / max(args.steps - args.warmup, 1))
            )
        for group, base in zip(opt.param_groups, (args.lr_enc, args.lr_dec)):
            group["lr"] = base * factor
        autocast = device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            pred = model(x).float()
        loss = (
            F.binary_cross_entropy_with_logits(pred[:, 0], y[:, 0])
            + 0.5 * dice_loss(pred[:, 0], y[:, 0])
            + 0.3 * F.binary_cross_entropy_with_logits(pred[:, 1], y[:, 1])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        if step % 100 == 0 or step == 1:
            rec = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "elapsed_sec": round(time.time() - t0, 2),
                "samples_per_sec": round(step * args.batch_size / max(time.time() - t0, 1e-6), 3),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if step % 1000 == 0 or step == args.steps:
            save_training_checkpoint(ckpt_path, model, ema, opt, step, args)
    torch.save(
        {"model": ema.module.state_dict(), "step": args.steps, "config": vars(args)},
        out_dir / "ema.pt",
    )
    write_json(
        out_dir / "done.json",
        {
            "status": "done",
            "finished": now(),
            "steps": args.steps,
            "ema_sha256": sha256_file(out_dir / "ema.pt"),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    )
    print(f"train fold{args.fold} done elapsed={(time.time()-t0)/3600:.2f}h", flush=True)


def parse_view(view: str) -> tuple[int, bool]:
    if view == "orig":
        return 0, False
    if view == "hflip":
        return 0, True
    base, *rest = view.split("_")
    return int(base[3:]) // 90, bool(rest and rest[0] == "hflip")


def torch_apply(x, view: str):
    torch, _, _ = torch_modules()
    k, flip = parse_view(view)
    if k:
        x = torch.rot90(x, k, (2, 3))
    if flip:
        x = torch.flip(x, (3,))
    return x.contiguous()


def torch_invert(x, view: str):
    torch, _, _ = torch_modules()
    k, flip = parse_view(view)
    if flip:
        x = torch.flip(x, (3,))
    if k:
        x = torch.rot90(x, -k, (2, 3))
    return x.contiguous()


def infer(args) -> None:
    torch, _, _ = torch_modules()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    work_root = Path(args.work_root)
    paths = cache_paths(work_root)
    imgs = np.load(paths["img"], mmap_mode="r")
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))["items"]
    stats = {m["index"]: (m["disk_mean"], m["disk_std"]) for m in meta}
    rows = [m for m in meta if m["fold"] == args.fold]
    if args.limit:
        rows = rows[: args.limit]
    ckpt = Path(args.out_root) / f"fold{args.fold}" / "ema.pt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = build_model(device, encoder_weights=None)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    out_dir = Path(args.out_root) / "view_cache" / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {
        "fold": args.fold,
        "version": MODEL_VERSION,
        "view_names": list(D4_VIEW_NAMES),
        "checkpoint_sha256": sha256_file(ckpt),
        "created": now(),
        "files": {},
    }
    t0 = time.time()
    with torch.no_grad():
        for pos, row in enumerate(rows, 1):
            target = out_dir / f"{row['stem']}.npz"
            if target.exists():
                continue
            raw = np.asarray(imgs[row["index"]])
            mean, std = stats[row["index"]]
            base = torch.from_numpy(normalize(raw, mean, std)[None, None]).to(device)
            probs = []
            for start in range(0, len(D4_VIEW_NAMES), args.infer_batch):
                names = D4_VIEW_NAMES[start : start + args.infer_batch]
                batch = torch.cat([torch_apply(base, name) for name in names], 0)
                batch = batch.to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = torch.sigmoid(model(batch)).float()
                for j, name in enumerate(names):
                    inv = torch_invert(pred[j : j + 1], name)[0].cpu().numpy()
                    probs.append(inv)
            arr = np.stack(probs)  # (8,2,H,W), float32
            mean_prob = arr.mean(axis=0)
            arrays = {
                "mean": np.round(mean_prob * 255).astype(np.uint8),
                "views": np.round(arr * 255).astype(np.uint8),
            }
            target.write_bytes(compressed_npz_bytes(arrays))
            if pos % 10 == 0 or pos == len(rows):
                print(f"infer fold{args.fold} {pos}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)
    for target in sorted(out_dir.glob("*.npz")):
        manifest["files"][target.name] = {"sha256": sha256_file(target), "bytes": target.stat().st_size}
    write_json(manifest_path, manifest)
    print(f"infer fold{args.fold} done files={len(manifest['files'])} elapsed={(time.time()-t0)/60:.1f}m", flush=True)


def gt_masks_for_record(coco: COCO, record_id: str) -> list[np.ndarray]:
    masks = []
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=[record_id])):
        if ann.get("iscrowd", 0):
            continue
        mask, _ = rasterize_annotation_record(ann, IMAGE_SIZE, IMAGE_SIZE)
        masks.append(mask.astype(bool))
    return masks


def evaluate(args) -> None:
    data_root = Path(args.data_root)
    coco, _, fold_map = load_inputs(data_root, Path(args.fold_csv))
    observations = build_observations(coco, fold_map)
    rows = [o for o in observations if o["fold"] == args.fold]
    if args.limit:
        rows = rows[: args.limit]
    cache_dir = Path(args.out_root) / "view_cache" / f"fold{args.fold}"
    thresholds = [float(x) for x in args.eval_thresholds.split(",")]
    evaluators = {t: PanopticQuality() for t in thresholds}
    counts = {t: {"images": 0, "annotator_images": 0, "pred_instances": 0} for t in thresholds}
    missing = []
    for obs in rows:
        path = cache_dir / f"{obs['stem']}.npz"
        if not path.exists():
            missing.append(path.name)
            continue
        mean_q = np.load(path)["mean"][0].astype(np.float32) / 255.0
        truth_sets = [gt_masks_for_record(coco, record_id) for record_id in obs["annotator_image_ids"]]
        for threshold in thresholds:
            pred = fixed_threshold_instances(mean_q, threshold=threshold, min_area=args.min_area)
            counts[threshold]["images"] += 1
            counts[threshold]["annotator_images"] += len(truth_sets)
            counts[threshold]["pred_instances"] += len(pred)
            for truth in truth_sets:
                evaluators[threshold].add(truth, pred)
    result = {"fold": args.fold, "missing": missing, "thresholds": {}}
    for threshold, evaluator in evaluators.items():
        result["thresholds"][str(threshold)] = {
            "pq": evaluator.score,
            "tp_count": len(evaluator.tp_ious),
            "fp_count": evaluator.fp_count,
            "fn_count": evaluator.fn_count,
            **counts[threshold],
        }
    out = Path(args.out_root) / f"eval_fold{args.fold}.json"
    write_json(out, result)
    print(json.dumps(result, indent=2), flush=True)


def wait_processes(procs: list[tuple[subprocess.Popen, Path, str]]) -> None:
    pending = {p: (log, label) for p, log, label in procs}
    while pending:
        time.sleep(20)
        for p, (log, label) in list(pending.items()):
            rc = p.poll()
            if rc is not None:
                print(f"{label} exited rc={rc}; log={log}", flush=True)
                if rc != 0:
                    for other in list(pending):
                        if other is not p and other.poll() is None:
                            other.terminate()
                    raise RuntimeError(f"{label} failed rc={rc}; inspect {log}")
                del pending[p]
        alive = sum(1 for p in pending if p.poll() is None)
        print(f"waiting workers alive={alive}", flush=True)


def run_parallel(args, mode: str) -> None:
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    procs = []
    for fold in args.folds:
        log = Path(args.out_root) / f"{mode}_fold{fold}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            mode,
            "--data-root", str(args.data_root),
            "--fold-csv", str(args.fold_csv),
            "--work-root", str(args.work_root),
            "--out-root", str(args.out_root),
            "--fold", str(fold),
            "--steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--infer-batch", str(args.infer_batch),
            "--num-workers", str(args.num_workers),
            "--warmup", str(args.warmup),
            "--lr-enc", str(args.lr_enc),
            "--lr-dec", str(args.lr_dec),
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.cpu:
            cmd.append("--cpu")
        f = log.open("w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT), log, f"{mode}-fold{fold}"))
    wait_processes(procs)


def run_all(args) -> None:
    prepare_cache(args)
    try:
        run_parallel(args, "train")
    except RuntimeError:
        logs = []
        for fold in args.folds:
            path = Path(args.out_root) / f"train_fold{fold}.log"
            logs.append(path.read_text(encoding="utf-8", errors="ignore")[-20000:] if path.exists() else "")
        if "out of memory" not in "\n".join(logs).lower():
            raise
        print("parallel training hit CUDA OOM; retrying folds sequentially", flush=True)
        for fold in args.folds:
            one = argparse.Namespace(**vars(args))
            one.folds = [fold]
            run_parallel(one, "train")
    run_parallel(args, "infer")
    for fold in args.folds:
        one = argparse.Namespace(**vars(args))
        one.fold = fold
        evaluate(one)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare-cache", "train", "infer", "evaluate", "all"])
    p.add_argument("--data-root", required=True)
    p.add_argument("--fold-csv", default=str(REPO_ROOT / "data" / "grouped_folds_train.csv"))
    p.add_argument("--work-root", default="/content/s1_work")
    p.add_argument("--out-root", default="/content/s1_output")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--infer-batch", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr-enc", type=float, default=2e-4)
    p.add_argument("--lr-dec", type=float, default=1e-3)
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--eval-thresholds", default="0.3,0.5,0.7")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    args = p.parse_args()
    if args.mode == "prepare-cache":
        prepare_cache(args)
    elif args.mode == "train":
        train(args)
    elif args.mode == "infer":
        infer(args)
    elif args.mode == "evaluate":
        evaluate(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
