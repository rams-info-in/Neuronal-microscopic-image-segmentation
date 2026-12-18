"""
Train one segmentation model on the combined FNC manifest.

Run from the project root:
    python scripts/train.py --smoke
    python scripts/train.py --set model.arch=FPN
    python scripts/train.py --set train.batch_size=2 --set data.split_col=role_2

Exit codes:
    0 = completed (or already completed)
    1 = unexpected error (traceback printed; running the same command again resumes)
    2 = configuration/data error
    3 = CUDA out of memory

Resuming: the full training state is saved to last.pt after every epoch. If a run is
interrupted, run the SAME command again and it continues from the last finished epoch.
Finished runs (done.json present) are skipped.
"""

import argparse
import gc
import hashlib
import json
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import yaml
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VALID_ARCHITECTURES = {"Unet", "UnetPlusPlus", "FPN", "DeepLabV3Plus"}
VALID_NORMALIZATIONS = {"imagenet", "percentile"}
VALID_LOSSES = {"bce", "dice", "bce_dice", "tversky", "focal"}


# ----------------------------------------------------------------------------- config
def load_config(path, overrides):
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if not isinstance(cfg, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set value {item!r}; expected key=value.")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise KeyError(f"Unknown configuration path: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def validate_config(cfg):
    required_sections = ("data", "model", "loss", "train")
    for section in required_sections:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")

    d, m, loss, tr = cfg["data"], cfg["model"], cfg["loss"], cfg["train"]
    required_data = ("manifest", "split_col", "crop", "crops_per_image",
                     "cell_crop_prob", "normalize")
    required_model = ("arch", "encoder", "encoder_weights")
    required_train = ("batch_size", "max_epochs", "patience", "lr",
                      "weight_decay", "amp", "num_workers", "noise_prob")

    for key in required_data:
        if key not in d:
            raise ValueError(f"Missing data.{key}")
    for key in required_model:
        if key not in m:
            raise ValueError(f"Missing model.{key}")
    for key in required_train:
        if key not in tr:
            raise ValueError(f"Missing train.{key}")

    if m["arch"] not in VALID_ARCHITECTURES:
        raise ValueError(f"model.arch must be one of {sorted(VALID_ARCHITECTURES)}")
    if d["normalize"] not in VALID_NORMALIZATIONS:
        raise ValueError(f"data.normalize must be one of {sorted(VALID_NORMALIZATIONS)}")
    if loss.get("name") not in VALID_LOSSES:
        raise ValueError(f"loss.name must be one of {sorted(VALID_LOSSES)}")

    if int(d["crop"]) <= 0 or int(d["crops_per_image"]) <= 0:
        raise ValueError("data.crop and data.crops_per_image must be positive.")
    if int(tr["batch_size"]) <= 0 or int(tr["max_epochs"]) <= 0 or int(tr["patience"]) <= 0:
        raise ValueError("batch_size, max_epochs and patience must be positive.")
    if int(d["crop"]) % 32 != 0:
        raise ValueError(
            f"data.crop must be divisible by 32 (got {d['crop']}); FPN, U-Net++ and DeepLabV3+ "
            "fail on other sizes."
        )
    if m["arch"] == "DeepLabV3Plus" and int(tr["batch_size"]) < 2:
        raise ValueError(
            "DeepLabV3Plus needs train.batch_size >= 2 (BatchNorm on a 1x1 feature map "
            "fails for a single image)."
        )
    if int(tr["num_workers"]) < 0:
        raise ValueError("train.num_workers cannot be negative.")
    if not 0 <= float(d["cell_crop_prob"]) <= 1:
        raise ValueError("data.cell_crop_prob must be between 0 and 1.")
    if not 0 <= float(tr["noise_prob"]) <= 1:
        raise ValueError("train.noise_prob must be between 0 and 1.")
    if float(tr["lr"]) <= 0 or float(tr["weight_decay"]) < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")

    cfg.setdefault("seed", 42)
    cfg.setdefault("output_dir", "results/runs")
    tr.setdefault("require_cuda", True)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Prefer reproducibility over cuDNN autotuning.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_run_name(cfg, user_name=None, smoke=False):
    if user_name:
        base = user_name
    else:
        d, m, tr = cfg["data"], cfg["model"], cfg["train"]
        base = (
            f"{m['arch']}_{m['encoder']}_{d['split_col']}_"
            f"{cfg['loss']['name']}_bs{tr['batch_size']}"
        )
    # Include the complete effective configuration so changed settings do not
    # accidentally reuse a completed run directory.
    payload = json.dumps(cfg, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    suffix = "_smoke" if smoke else ""
    return f"{base}_{digest}{suffix}"


# ----------------------------------------------------------------------------- data
class CropDataset(torch.utils.data.Dataset):
    """
    Images are cached in RAM. Training crops are sampled on demand.
    Validation crop coordinates are fixed once, so epoch-to-epoch metrics
    use the same crop locations.
    """

    def __init__(self, df, crop, crops_per_image, cell_prob, train,
                 normalize, noise_prob, seed):
        self.crop = int(crop)
        self.k = int(crops_per_image)
        self.cell_prob = float(cell_prob)
        self.train = bool(train)
        self.normalize = normalize
        self.noise_prob = float(noise_prob)
        self.rng = np.random.default_rng(seed)
        self.items = []
        self.array_bytes = 0

        for row in df.itertuples(index=False):
            image_path = Path(row.image_path)
            mask_path = Path(row.mask_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            if not mask_path.is_file():
                raise FileNotFoundError(f"Mask file not found: {mask_path}")

            with Image.open(image_path) as image_handle:
                img = np.asarray(image_handle.convert("RGB"))
            with Image.open(mask_path) as mask_handle:
                mask_raw = np.asarray(mask_handle)

            if mask_raw.ndim == 3:
                mask_raw = mask_raw[..., 0]

            values = set(np.unique(mask_raw).tolist())
            if not values.issubset({0, 255}):
                raise ValueError(
                    f"Unexpected mask values {sorted(values)} in {mask_path}; "
                    "this pipeline expects masks encoded as 0 and 255."
                )
            if img.shape[:2] != mask_raw.shape:
                raise ValueError(
                    f"Image/mask size mismatch: {image_path} {img.shape[:2]} "
                    f"vs {mask_path} {mask_raw.shape}"
                )
            if min(mask_raw.shape) < self.crop:
                raise ValueError(
                    f"Image {image_path} is smaller than crop size {self.crop}: "
                    f"{mask_raw.shape}"
                )
            if not np.isfinite(img).all():
                raise ValueError(f"Image contains non-finite values: {image_path}")

            mask = (mask_raw > 0).astype(np.uint8)
            foreground = np.argwhere(mask)
            # Keep a bounded coordinate sample to limit RAM use. Sampling is
            # pixel-weighted, not cell-instance-weighted.
            if len(foreground) > 2000:
                foreground = foreground[
                    self.rng.choice(len(foreground), 2000, replace=False)
                ]

            # Estimate robust intensity limits separately for R, G and B.
            sampled = img[::8, ::8, :].astype(np.float32)
            channel_limits = np.percentile(sampled, [1.0, 99.8], axis=(0, 1))
            lo = channel_limits[0].astype(np.float32)
            hi = channel_limits[1].astype(np.float32)

            collection = str(row.dataset)
            self.items.append({
                "img": img,
                "mask": mask,
                "fg": foreground,
                "lo": lo,
                "hi": hi,
                "collection": collection,
                "image_path": str(image_path),
            })
            self.array_bytes += img.nbytes + mask.nbytes + foreground.nbytes

        self.ram_gb = self.array_bytes / (1024 ** 3)

        if self.train:
            self.aug = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=15, p=0.5, border_mode=0),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.5
                ),
            ])
        else:
            val_rng = np.random.default_rng(seed + 1)
            self.fixed = [
                (i, *self._pick(item, j % 2 == 0, val_rng))
                for i, item in enumerate(self.items)
                for j in range(self.k)
            ]

    def _pick(self, item, cell_centred, rng):
        height, width = item["mask"].shape
        crop = self.crop

        if cell_centred and len(item["fg"]):
            cy, cx = item["fg"][rng.integers(len(item["fg"]))]
            cy += rng.integers(-crop // 4, crop // 4 + 1)
            cx += rng.integers(-crop // 4, crop // 4 + 1)
            y0 = int(np.clip(cy - crop // 2, 0, height - crop))
            x0 = int(np.clip(cx - crop // 2, 0, width - crop))
        else:
            y0 = int(rng.integers(0, height - crop + 1))
            x0 = int(rng.integers(0, width - crop + 1))
        return y0, x0

    def __len__(self):
        return len(self.items) * self.k

    def __getitem__(self, idx):
        crop = self.crop
        if self.train:
            image_index = idx % len(self.items)
            item = self.items[image_index]
            y0, x0 = self._pick(
                item, self.rng.random() < self.cell_prob, self.rng
            )
        else:
            image_index, y0, x0 = self.fixed[idx]
            item = self.items[image_index]

        img = np.ascontiguousarray(
            item["img"][y0:y0 + crop, x0:x0 + crop]
        )
        mask = np.ascontiguousarray(
            item["mask"][y0:y0 + crop, x0:x0 + crop]
        )

        if self.train:
            transformed = self.aug(image=img, mask=mask)
            img, mask = transformed["image"], transformed["mask"]

        x = img.astype(np.float32)
        if self.train and self.rng.random() < self.noise_prob:
            sigma = self.rng.uniform(2.0, 8.0)
            noise = self.rng.normal(0.0, sigma, x.shape).astype(np.float32)
            x = np.clip(x + noise, 0, 255)

        if self.normalize == "percentile":
            denominator = np.maximum(item["hi"] - item["lo"], 1.0)
            x = np.clip((x - item["lo"]) / denominator, 0.0, 1.0)
            # Percentile mode is independent: do not apply ImageNet
            # mean/std a second time.
        else:
            x = x / 255.0
            x = (x - IMAGENET_MEAN) / IMAGENET_STD

        x = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
        y = np.ascontiguousarray(mask[None, ...], dtype=np.float32)
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            item["collection"],
            image_index,
        )


def worker_init_fn(worker_id):
    """Give each worker an independent NumPy RNG if workers are enabled."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        worker_seed = torch.initial_seed() % (2 ** 32)
        info.dataset.rng = np.random.default_rng(worker_seed)


# ----------------------------------------------------------------------------- losses / metrics
def build_loss(name):
    bce = smp.losses.SoftBCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    tversky = smp.losses.TverskyLoss(
        mode="binary", alpha=0.3, beta=0.7, from_logits=True
    )
    focal = smp.losses.FocalLoss(mode="binary", alpha=None, gamma=2.0)
    table = {
        "bce": bce,
        "dice": dice,
        "tversky": tversky,
        "focal": focal,
        "bce_dice": lambda pred, target: (
            0.5 * bce(pred, target) + 0.5 * dice(pred, target)
        ),
    }
    return table[name]


METRIC_NAMES = (
    "accuracy", "precision", "recall", "sensitivity",
    "specificity", "dice", "f1", "iou",
)


def counts_to_metrics(tp, fp, fn, tn):
    """Pixel-level metrics from confusion counts.

    A 0/0 case returns 0.0 (same convention as dice_iou_from_counts).
    Dice and F1 are mathematically identical, as are recall and sensitivity;
    both names are kept for reporting convenience.
    """
    tp, fp, fn, tn = float(tp), float(fp), float(fn), float(tn)
    recall = tp / max(tp + fn, 1.0)
    dice = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
        "precision": tp / max(tp + fp, 1.0),
        "recall": recall,
        "sensitivity": recall,
        "specificity": tn / max(tn + fp, 1.0),
        "dice": dice,
        "f1": dice,
        "iou": tp / max(tp + fp + fn, 1.0),
    }


class ConfusionAccumulator:
    """Pixel-level TP/FP/FN/TN counts, overall and per collection.

    Counts stay on the device as int64 and are moved to the CPU once per epoch,
    so there is no per-batch GPU synchronisation.
    """

    def __init__(self, collections, device):
        self.names = list(collections)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.counts = torch.zeros(len(self.names), 4, dtype=torch.long, device=device)

    def update(self, logits, targets, collections):
        predictions = torch.sigmoid(logits.float()) > 0.5
        truth = targets > 0.5
        dims = (1, 2, 3)
        per_sample = torch.stack(
            [
                (predictions & truth).sum(dim=dims),      # TP
                (predictions & ~truth).sum(dim=dims),     # FP
                (~predictions & truth).sum(dim=dims),     # FN
                (~predictions & ~truth).sum(dim=dims),    # TN
            ],
            dim=1,
        ).long()
        rows = torch.tensor(
            [self.index[str(name)] for name in collections], device=per_sample.device
        )
        self.counts.index_add_(0, rows, per_sample)

    def metrics(self):
        counts = self.counts.cpu().numpy()
        result = {"all": counts_to_metrics(*counts.sum(axis=0))}
        for name, i in self.index.items():
            result[name] = counts_to_metrics(*counts[i])
        return result


def extra_metric_columns(collections):
    """New epochs.csv columns. train_dice/train_iou already exist, so they are not repeated."""
    columns = [f"train_{m}" for m in METRIC_NAMES if m not in ("dice", "iou")]
    columns += [f"val_{m}" for m in METRIC_NAMES]
    for split in ("train", "val"):
        for name in collections:
            columns += [f"{split}_{name}_{m}" for m in METRIC_NAMES]
    return columns


def extra_metric_values(train_metrics, val_metrics, collections):
    values = {}
    for m in METRIC_NAMES:
        if m not in ("dice", "iou"):
            values[f"train_{m}"] = train_metrics["all"][m]
        values[f"val_{m}"] = val_metrics["all"][m]
    for split, metrics in (("train", train_metrics), ("val", val_metrics)):
        for name in collections:
            for m in METRIC_NAMES:
                values[f"{split}_{name}_{m}"] = metrics[name][m]
    return values


def dice_iou_from_counts(tp, fp, fn):
    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    iou = tp / max(tp + fp + fn, 1.0)
    return dice, iou


@torch.no_grad()
def validate(model, loader, loss_fn, device, amp, collection_names):
    model.eval()
    total_loss = 0.0
    sample_count = 0
    total_tp = total_fp = total_fn = 0.0
    image_counts = {}
    collection_counts = {}
    confusion = ConfusionAccumulator(collection_names, device)

    for x, y, collections, image_indices in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp
        ):
            logits = model(x)

        logits = logits.float()
        confusion.update(logits, y, collections)
        loss = loss_fn(logits, y)
        total_loss += loss.item() * x.size(0)
        sample_count += x.size(0)

        predictions = torch.sigmoid(logits) > 0.5
        truth = y > 0.5
        for batch_index in range(x.size(0)):
            pred_i = predictions[batch_index]
            true_i = truth[batch_index]
            tp = (pred_i & true_i).sum().item()
            fp = (pred_i & ~true_i).sum().item()
            fn = (~pred_i & true_i).sum().item()

            total_tp += tp
            total_fp += fp
            total_fn += fn

            image_key = (str(collections[batch_index]), int(image_indices[batch_index]))
            counts = image_counts.setdefault(image_key, [0.0, 0.0, 0.0])
            counts[0] += tp
            counts[1] += fp
            counts[2] += fn

            collection = str(collections[batch_index])
            c_counts = collection_counts.setdefault(collection, [0.0, 0.0, 0.0])
            c_counts[0] += tp
            c_counts[1] += fp
            c_counts[2] += fn

    micro_dice, micro_iou = dice_iou_from_counts(
        total_tp, total_fp, total_fn
    )
    # An image group with no true foreground and no predicted foreground is a correct
    # empty prediction and scores 1.0 (otherwise empty crops would pull the mean down).
    per_image_dice = [
        1.0 if sum(counts) == 0 else dice_iou_from_counts(*counts)[0]
        for counts in image_counts.values()
    ]
    mean_image_dice = float(np.mean(per_image_dice)) if per_image_dice else 0.0

    per_collection = {}
    for collection, counts in collection_counts.items():
        dice, iou = dice_iou_from_counts(*counts)
        per_collection[collection] = {
            "dice": float(dice),
            "iou": float(iou),
            "tp": int(counts[0]),
            "fp": int(counts[1]),
            "fn": int(counts[2]),
        }

    return {
        "loss": total_loss / max(sample_count, 1),
        "micro_dice": micro_dice,
        "micro_iou": micro_iou,
        "mean_image_dice": mean_image_dice,
        "per_collection": per_collection,
        "confusion": confusion.metrics(),
    }


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", action="append", default=[],
                        help="Override a YAML value, e.g. model.arch=FPN")
    parser.add_argument("--name", default=None, help="Optional readable run-name prefix")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a tiny pipeline test on a few images per collection")
    parser.add_argument("--stop-after", type=int, default=None,
                        help="TESTING ONLY: simulate a crash after this many epochs")
    args = parser.parse_args()

    try:
        cfg = validate_config(load_config(args.config, args.set))
        if args.smoke:
            cfg["train"]["max_epochs"] = 2
            cfg["data"]["crops_per_image"] = 2

        seed_everything(int(cfg["seed"]))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_cfg = cfg["train"]
        amp = bool(train_cfg["amp"]) and device.type == "cuda"

        if train_cfg.get("require_cuda", True) and device.type != "cuda":
            raise ValueError(
                "CUDA is required by train.require_cuda=true, but CUDA is unavailable. "
                "Check the PyTorch CUDA build and NVIDIA driver."
            )

        data_cfg = cfg["data"]
        model_cfg = cfg["model"]
        run_name = make_run_name(cfg, args.name, args.smoke)
        output_dir = Path(cfg["output_dir"]) / run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        if (output_dir / "done.json").exists():
            print(f"[skip] {run_name} already completed with this configuration.")
            return 0

        manifest_path = Path(data_cfg["manifest"])
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        df = pd.read_csv(manifest_path)
        required_columns = {
            "image_path", "mask_path", "dataset", data_cfg["split_col"]
        }
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"Manifest is missing required columns: {sorted(missing_columns)}"
            )
        if df.empty:
            raise ValueError("Manifest contains no rows.")

        split_values = set(df[data_cfg["split_col"]].dropna().astype(str))
        if not {"train", "val"}.issubset(split_values):
            raise ValueError(
                f"{data_cfg['split_col']} must contain both 'train' and 'val'; "
                f"found {sorted(split_values)}"
            )

        train_df = df[df[data_cfg["split_col"]] == "train"].copy()
        val_df = df[df[data_cfg["split_col"]] == "val"].copy()

        # Leakage guards: validation and test images must never be seen in training.
        train_paths = set(train_df["image_path"])
        val_paths = set(val_df["image_path"])
        test_paths = set(df.loc[df[data_cfg["split_col"]] == "test", "image_path"])
        if train_paths & val_paths:
            raise ValueError(f"{len(train_paths & val_paths)} image(s) appear in both train and val.")
        if test_paths & (train_paths | val_paths):
            raise ValueError("Test images appear in the train or validation split.")
        if "animal_id" in df.columns:
            shared = set(train_df["animal_id"].astype(str)) & set(val_df["animal_id"].astype(str))
            if shared:
                raise ValueError(
                    f"{len(shared)} animal(s) appear in both train and val, e.g. {sorted(shared)[:5]}"
                )
        else:
            warnings.warn("Manifest has no animal_id column; animal-level leakage was not checked.")

        if args.smoke:
            train_df = train_df.groupby("dataset", group_keys=False).head(6)
            val_df = val_df.groupby("dataset", group_keys=False).head(3)

        if train_df.empty or val_df.empty:
            raise ValueError(
                f"Empty train/validation split: train={len(train_df)}, val={len(val_df)}"
            )

        duplicate_images = int(train_df["image_path"].duplicated().sum())
        if duplicate_images:
            warnings.warn(
                f"Training manifest contains {duplicate_images} duplicate image paths."
            )

        collections = sorted(df["dataset"].dropna().astype(str).unique().tolist())
        print(f"Run: {run_name}")
        print(f"Device: {device} | AMP: {amp} | CUDA required: "
              f"{train_cfg.get('require_cuda', True)}")
        print(f"Images: train={len(train_df)}, val={len(val_df)}")
        print(f"Collections in manifest: {collections}")

        if int(train_cfg["num_workers"]) > 0:
            warnings.warn(
                "num_workers > 0 may duplicate the in-RAM image cache on Windows. "
                "Keep num_workers=0 unless RAM use has been measured."
            )

        load_start = time.time()
        train_ds = CropDataset(
            train_df, data_cfg["crop"], data_cfg["crops_per_image"],
            data_cfg["cell_crop_prob"], True, data_cfg["normalize"],
            train_cfg["noise_prob"], cfg["seed"]
        )
        val_ds = CropDataset(
            val_df, data_cfg["crop"], 2, 0.5, False,
            data_cfg["normalize"], 0.0, cfg["seed"]
        )
        total_cache_gb = train_ds.ram_gb + val_ds.ram_gb
        print(
            f"Loaded image arrays in {time.time() - load_start:.1f}s; "
            f"estimated array cache={total_cache_gb:.2f} GiB "
            "(excludes Python/PIL/temporary overhead)."
        )

        # Inspect a deterministic dataset sample without consuming the training
        # DataLoader's shuffle generator or the training dataset RNG.
        sample_x, sample_y, _, _ = train_ds[0]
        print(
            f"Sample: x={tuple(sample_x.shape)} "
            f"mean={sample_x.mean():.3f} std={sample_x.std():.3f} | "
            f"mask_values={sorted(torch.unique(sample_y).tolist())} | "
            f"foreground={sample_y.mean().item() * 100:.2f}%"
        )

        generator = torch.Generator()
        generator.manual_seed(int(cfg["seed"]))
        worker_count = int(train_cfg["num_workers"])

        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=True,
            num_workers=worker_count,
            # A last batch of exactly 1 image breaks BatchNorm layers (e.g. DeepLabV3+),
            # so drop it only in that case.
            drop_last=(len(train_ds) % int(train_cfg["batch_size"]) == 1),
            pin_memory=(device.type == "cuda"),
            generator=generator,
            worker_init_fn=worker_init_fn if worker_count > 0 else None,
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            num_workers=worker_count,
            pin_memory=(device.type == "cuda"),
            worker_init_fn=worker_init_fn if worker_count > 0 else None,
        )

        if len(train_loader) == 0:
            raise ValueError(
                "Training DataLoader has zero batches. Check dataset size and batch size."
            )

        # All CUDA allocations, including model transfer and optimizer setup,
        # are inside the OOM handler so the experiment runner can detect OOM.
        model = optimizer = None
        try:
            encoder_weights = (
                None if str(model_cfg["encoder_weights"]).lower() == "none"
                else model_cfg["encoder_weights"]
            )
            model_class = getattr(smp, model_cfg["arch"], None)
            if model_class is None:
                raise ValueError(f"SMP does not provide architecture {model_cfg['arch']}")

            model = model_class(
                encoder_name=model_cfg["encoder"],
                encoder_weights=encoder_weights,
                in_channels=3,
                classes=1,
            ).to(device)

            parameter_count = sum(p.numel() for p in model.parameters())
            print(
                f"Model: {model_cfg['arch']} + {model_cfg['encoder']} "
                f"({encoder_weights}) | parameters={parameter_count / 1e6:.2f} M"
            )

            loss_fn = build_loss(cfg["loss"]["name"])
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(train_cfg["lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3
            )
            scaler = torch.amp.GradScaler("cuda", enabled=amp)

            log_path = output_dir / "epochs.csv"
            columns = [
                "epoch", "train_loss", "train_dice", "train_iou",
                "val_loss", "val_micro_dice", "val_micro_iou",
                "val_mean_image_dice", "val_dice_by_collection",
                "lr", "epoch_s", "peak_alloc_mb", "peak_reserved_mb",
            ] + extra_metric_columns(collections)
            last_path = output_dir / "last.pt"
            best_dice = -1.0
            best_epoch = 0
            bad_epochs = 0
            peak_allocated = 0.0
            peak_reserved = 0.0
            epochs_run = 0
            elapsed_before = 0.0
            resumed_from = None
            start_epoch = 1

            if last_path.exists() and log_path.exists():
                # An earlier attempt was interrupted: continue from its last finished epoch.
                if pd.read_csv(log_path, nrows=0).columns.tolist() != columns:
                    raise ValueError(
                        f"{log_path} does not match the current metric columns; "
                        "move or delete this run folder and start again."
                    )
                checkpoint = torch.load(last_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint["model"])
                optimizer.load_state_dict(checkpoint["optimizer"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                scaler.load_state_dict(checkpoint["scaler"])
                best_dice = checkpoint["best_dice"]
                best_epoch = checkpoint["best_epoch"]
                bad_epochs = checkpoint["bad_epochs"]
                peak_allocated = checkpoint["peak_allocated"]
                peak_reserved = checkpoint["peak_reserved"]
                elapsed_before = checkpoint["elapsed"]
                resumed_from = epochs_run = checkpoint["epoch"]
                start_epoch = resumed_from + 1
                print(
                    f"RESUMING from epoch {resumed_from} (best validation micro-Dice so far "
                    f"{best_dice:.4f} at epoch {best_epoch})"
                )
            else:
                pd.DataFrame(columns=columns).to_csv(log_path, index=False)

            start_time = time.time()

            for epoch in range(start_epoch, int(train_cfg["max_epochs"]) + 1):
                if bad_epochs >= int(train_cfg["patience"]):
                    break  # resumed after the early-stopping decision had already been made
                model.train()
                epoch_start = time.time()
                train_loss_sum = 0.0
                train_samples = 0
                train_confusion = ConfusionAccumulator(collections, device)

                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                for x, y, batch_collections, _image_indices in train_loader:
                    x = x.to(device, non_blocking=(device.type == "cuda"))
                    y = y.to(device, non_blocking=(device.type == "cuda"))
                    optimizer.zero_grad(set_to_none=True)

                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=amp
                    ):
                        logits = model(x)

                    loss = loss_fn(logits.float(), y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    train_loss_sum += loss.item() * x.size(0)
                    train_samples += x.size(0)
                    train_confusion.update(logits.detach(), y, batch_collections)

                if train_samples == 0:
                    raise ValueError("No training samples were processed.")

                train_loss = train_loss_sum / train_samples
                train_metrics = train_confusion.metrics()
                train_dice = train_metrics["all"]["dice"]
                train_iou = train_metrics["all"]["iou"]
                val_metrics = validate(
                    model, val_loader, loss_fn, device, amp, collections
                )
                scheduler.step(val_metrics["micro_dice"])

                allocated_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda" else 0.0
                )
                reserved_mb = (
                    torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                    if device.type == "cuda" else 0.0
                )
                peak_allocated = max(peak_allocated, allocated_mb)
                peak_reserved = max(peak_reserved, reserved_mb)
                current_lr = optimizer.param_groups[0]["lr"]
                epoch_seconds = time.time() - epoch_start

                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_dice": train_dice,
                    "train_iou": train_iou,
                    "val_loss": val_metrics["loss"],
                    "val_micro_dice": val_metrics["micro_dice"],
                    "val_micro_iou": val_metrics["micro_iou"],
                    "val_mean_image_dice": val_metrics["mean_image_dice"],
                    "val_dice_by_collection": json.dumps(
                        {
                            key: value["dice"]
                            for key, value in val_metrics["per_collection"].items()
                        },
                        sort_keys=True,
                    ),
                    "lr": current_lr,
                    "epoch_s": epoch_seconds,
                    "peak_alloc_mb": allocated_mb,
                    "peak_reserved_mb": reserved_mb,
                }
                row.update(extra_metric_values(
                    train_metrics, val_metrics["confusion"], collections
                ))
                pd.DataFrame([row])[columns].to_csv(
                    log_path, mode="a", header=False, index=False
                )

                vm = val_metrics["confusion"]["all"]
                print(
                    f"Epoch {epoch:02d} | train loss={train_loss:.4f} "
                    f"dice={train_dice:.4f} IoU={train_iou:.4f} | "
                    f"val loss={val_metrics['loss']:.4f} "
                    f"micro-Dice={val_metrics['micro_dice']:.4f} "
                    f"mean-image-Dice={val_metrics['mean_image_dice']:.4f} "
                    f"IoU={val_metrics['micro_iou']:.4f} "
                    f"P={vm['precision']:.3f} R={vm['recall']:.3f} "
                    f"Spec={vm['specificity']:.4f} | "
                    f"collection Dice={row['val_dice_by_collection']} | "
                    f"lr={current_lr:.2e} | {epoch_seconds:.1f}s | "
                    f"peak allocated={allocated_mb:.0f} MiB"
                )

                epochs_run = epoch
                if val_metrics["micro_dice"] > best_dice + 1e-4:
                    best_dice = val_metrics["micro_dice"]
                    best_epoch = epoch
                    bad_epochs = 0
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "cfg": cfg,
                            "epoch": epoch,
                            "val_micro_dice": best_dice,
                            "val_metrics": val_metrics,
                        },
                        output_dir / "best.pt",
                    )
                else:
                    bad_epochs += 1

                # Full training state after every epoch, written to a temporary file first so an
                # interruption cannot corrupt last.pt. Removed when the run completes.
                temporary_path = output_dir / "last.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "best_dice": best_dice,
                        "best_epoch": best_epoch,
                        "bad_epochs": bad_epochs,
                        "peak_allocated": peak_allocated,
                        "peak_reserved": peak_reserved,
                        "elapsed": elapsed_before + time.time() - start_time,
                    },
                    temporary_path,
                )
                temporary_path.replace(last_path)

                if args.stop_after is not None and epoch == args.stop_after:
                    print(f"[test] simulated crash after epoch {epoch}")
                    return 1

                if bad_epochs >= int(train_cfg["patience"]):
                    print(f"Early stopping at epoch {epoch}.")
                    break

            summary = {
                "name": run_name,
                "arch": model_cfg["arch"],
                "encoder": model_cfg["encoder"],
                "params_M": round(parameter_count / 1e6, 2),
                "best_val_micro_dice": round(best_dice, 4),
                "best_epoch": best_epoch,
                "epochs_run": epochs_run,
                "train_time_s": round(elapsed_before + time.time() - start_time, 1),
                "resumed_from_epoch": resumed_from,
                "peak_alloc_mb": round(peak_allocated, 1),
                "peak_reserved_mb": round(peak_reserved, 1),
                "cfg": cfg,
                "torch": torch.__version__,
                "smp": smp.__version__,
                "device": str(device),
                "validation_metrics_definition": (
                    "Fixed validation crops; micro Dice/IoU aggregate pixels "
                    "over all crops; mean-image Dice averages crop-level image "
                    "groups; collection Dice aggregates pixels within collection."
                ),
            }
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, default=str),
                encoding="utf-8",
            )
            (output_dir / "done.json").write_text(
                json.dumps(
                    {"completed": True, "run_name": run_name},
                    indent=2,
                ),
                encoding="utf-8",
            )
            last_path.unlink(missing_ok=True)  # only needed while the run is in progress
            print(
                f"Completed. Best validation micro-Dice={best_dice:.4f} "
                f"at epoch {best_epoch}. Output: {output_dir}"
            )
            return 0

        except torch.cuda.OutOfMemoryError:
            (output_dir / "failed_oom.txt").write_text(
                f"CUDA out of memory; batch_size={train_cfg['batch_size']}\n",
                encoding="utf-8",
            )
            print("CUDA OUT OF MEMORY: this run should be retried with a smaller batch.")
            if model is not None:
                del model
            if optimizer is not None:
                del optimizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return 3

    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"ERROR (configuration/data): {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2
    except Exception:
        print("ERROR (unexpected). Running the same command again resumes from the "
              "last finished epoch.", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
