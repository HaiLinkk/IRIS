"""Generate predicted iris masks and 200x200 ROIs for CASIA-Iris-Interval.

Run this script after training the U-Net checkpoint. It keeps left and right
irises as separate recognition classes (for example S1001L and S1001R).
"""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_ROOT = Path(r"E:\IRIS\Dataset\CASIA-Iris-Interval")
MODEL_PATH = Path(
    r"E:\IRIS\Code\pycharm\Iris_segmentation\best_unet_casia_operatorA.pth"
)
OUTPUT_ROOT = Path(r"E:\IRIS\Dataset\CASIA-Iris-Interval-Processed")

MODEL_INPUT_SIZE = 384
ROI_SIZE = 200
THRESHOLD = 0.5

# Batch size 1 is safe for a GTX 1650 Ti with 4 GB VRAM.
BATCH_SIZE = 1
NUM_WORKERS = 0

# True lets the script resume without recomputing completed images.
# Set True only when you intentionally want to regenerate every output.
OVERWRITE = False

# Use 20 for a short visual test. Change back to None for all 2,639 images.
MAX_IMAGES: int | None = None

# Recommended biometric class definition: a person's left and right irises are
# different classes. Example class folders: S1001L and S1001R.
CLASS_MODE = "subject_eye"

IMAGE_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGE_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


# ---------------------------------------------------------------------------
# U-Net architecture (must match the training notebook exactly)
# ---------------------------------------------------------------------------

def unet_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, n_classes: int = 1) -> None:
        super().__init__()

        self.downsample = nn.MaxPool2d(kernel_size=2)
        self.upsample = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )

        self.block_down1 = unet_block(3, 64)
        self.block_down2 = unet_block(64, 128)
        self.block_down3 = unet_block(128, 256)
        self.block_down4 = unet_block(256, 512)
        self.block_neck = unet_block(512, 1024)

        self.block_up1 = unet_block(1024 + 512, 512)
        self.block_up2 = unet_block(512 + 256, 256)
        self.block_up3 = unet_block(256 + 128, 128)
        self.block_up4 = unet_block(128 + 64, 64)
        self.conv_cls = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.block_down1(x)
        x = self.downsample(x1)

        x2 = self.block_down2(x)
        x = self.downsample(x2)

        x3 = self.block_down3(x)
        x = self.downsample(x3)

        x4 = self.block_down4(x)
        x = self.downsample(x4)

        x = self.block_neck(x)

        x = self.upsample(x)
        x = torch.cat((x4, x), dim=1)
        x = self.block_up1(x)

        x = self.upsample(x)
        x = torch.cat((x3, x), dim=1)
        x = self.block_up2(x)

        x = self.upsample(x)
        x = torch.cat((x2, x), dim=1)
        x = self.block_up3(x)

        x = self.upsample(x)
        x = torch.cat((x1, x), dim=1)
        x = self.block_up4(x)

        return self.conv_cls(x)


# ---------------------------------------------------------------------------
# Dataset and image processing
# ---------------------------------------------------------------------------

class InferenceDataset(Dataset):
    def __init__(self, image_paths: list[Path]) -> None:
        self.image_paths = image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.image_paths[index]
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.resize(
            image_rgb,
            (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )
        image = image_rgb.astype(np.float32) / 255.0
        image = (image - IMAGE_MEAN) / IMAGE_STD
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        return tensor, str(path)


def extract_identity(image_stem: str) -> tuple[str, str, str]:
    match = re.match(r"^(S\d{4})([LR])", image_stem)
    if match is None:
        raise ValueError(f"Unexpected CASIA filename: {image_stem}")

    subject = match.group(1)
    side = match.group(2)
    class_name = f"{subject}{side}" if CLASS_MODE == "subject_eye" else subject
    return subject, side, class_name


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    number, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    if number <= 1:
        return np.zeros_like(binary)

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest_label).astype(np.uint8) * 255


def clean_mask(mask: np.ndarray) -> np.ndarray:
    binary = (mask >= 128).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return keep_largest_component(binary)


def crop_square_roi(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    points = cv2.findNonZero((mask > 0).astype(np.uint8))
    if points is None:
        raise ValueError("Predicted mask contains no foreground pixels")

    x, y, width, height = cv2.boundingRect(points)
    side = max(width, height)
    center_x = x + width / 2.0
    center_y = y + height / 2.0

    x1 = int(round(center_x - side / 2.0))
    y1 = int(round(center_y - side / 2.0))
    x2 = x1 + side
    y2 = y1 + side

    image_height, image_width = image.shape[:2]
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - image_width)
    pad_bottom = max(0, y2 - image_height)

    masked = cv2.bitwise_and(image, image, mask=mask)
    padded = cv2.copyMakeBorder(
        masked,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    x1 += pad_left
    x2 += pad_left
    y1 += pad_top
    y2 += pad_top
    crop = padded[y1:y2, x1:x2]

    if crop.size == 0:
        raise ValueError("ROI crop is empty")

    return cv2.resize(crop, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)


def load_model(device: torch.device) -> tuple[UNet, dict]:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = UNet(n_classes=1).to(device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model, checkpoint


def main() -> None:
    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {INPUT_ROOT}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {MODEL_PATH}")

    image_paths = sorted(INPUT_ROOT.rglob("*.jpg"))
    if not image_paths:
        raise RuntimeError(f"No JPG images found under {INPUT_ROOT}")
    if MAX_IMAGES is not None:
        image_paths = image_paths[:MAX_IMAGES]

    mask_root = OUTPUT_ROOT / "predicted_masks"
    roi_root = OUTPUT_ROOT / "ROI_output"
    manifest_path = OUTPUT_ROOT / "roi_manifest.csv"
    failure_path = OUTPUT_ROOT / "roi_failures.csv"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Input images: {len(image_paths)}")
    print(f"Model: {MODEL_PATH}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, checkpoint = load_model(device)
    if isinstance(checkpoint, dict):
        print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"Best validation IoU: {checkpoint.get('best_val_iou', 'unknown')}")

    dataset = InferenceDataset(image_paths)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    completed = 0
    skipped = 0
    start_time = time.time()

    with torch.inference_mode():
        for tensors, path_strings in tqdm(loader, desc="Generating ROIs"):
            tensors = tensors.to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                probabilities = torch.sigmoid(model(tensors))

            predicted = (probabilities >= THRESHOLD).to(torch.uint8).cpu().numpy()

            for batch_index, path_string in enumerate(path_strings):
                source_path = Path(path_string)
                try:
                    subject, side, class_name = extract_identity(source_path.stem)
                    relative_mask_path = mask_root / subject / side / f"{source_path.stem}.png"
                    roi_path = roi_root / class_name / f"{source_path.stem}.jpg"

                    if (
                        not OVERWRITE
                        and relative_mask_path.exists()
                        and roi_path.exists()
                    ):
                        skipped += 1
                        records.append(
                            {
                                "source": str(source_path),
                                "predicted_mask": str(relative_mask_path),
                                "roi": str(roi_path),
                                "class": class_name,
                                "subject": subject,
                                "side": side,
                                "foreground_ratio": "",
                                "status": "skipped_existing",
                            }
                        )
                        continue

                    original = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if original is None:
                        raise FileNotFoundError(f"Cannot read source image: {source_path}")

                    mask_384 = predicted[batch_index, 0] * 255
                    mask_original = cv2.resize(
                        mask_384,
                        (original.shape[1], original.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    mask_original = clean_mask(mask_original)

                    foreground_ratio = float(np.count_nonzero(mask_original)) / float(
                        mask_original.size
                    )
                    if foreground_ratio < 0.01 or foreground_ratio > 0.80:
                        raise ValueError(
                            f"Suspicious foreground ratio: {foreground_ratio:.4f}"
                        )

                    roi = crop_square_roi(original, mask_original)

                    relative_mask_path.parent.mkdir(parents=True, exist_ok=True)
                    roi_path.parent.mkdir(parents=True, exist_ok=True)

                    if not cv2.imwrite(str(relative_mask_path), mask_original):
                        raise OSError(f"Cannot save mask: {relative_mask_path}")
                    if not cv2.imwrite(
                        str(roi_path),
                        roi,
                        (cv2.IMWRITE_JPEG_QUALITY, 95),
                    ):
                        raise OSError(f"Cannot save ROI: {roi_path}")

                    completed += 1
                    records.append(
                        {
                            "source": str(source_path),
                            "predicted_mask": str(relative_mask_path),
                            "roi": str(roi_path),
                            "class": class_name,
                            "subject": subject,
                            "side": side,
                            "foreground_ratio": f"{foreground_ratio:.6f}",
                            "status": "ok",
                        }
                    )
                except Exception as error:  # continue and record problematic images
                    failures.append(
                        {
                            "source": str(source_path),
                            "error": repr(error),
                        }
                    )

    fieldnames = (
        "source",
        "predicted_mask",
        "roi",
        "class",
        "subject",
        "side",
        "foreground_ratio",
        "status",
    )
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    with failure_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=("source", "error"))
        writer.writeheader()
        writer.writerows(failures)

    roi_count = len(list(roi_root.rglob("*.jpg")))
    mask_count = len(list(mask_root.rglob("*.png")))
    elapsed_minutes = (time.time() - start_time) / 60.0

    print("\nProcessing finished")
    print(f"Newly completed: {completed}")
    print(f"Skipped existing: {skipped}")
    print(f"Failures: {len(failures)}")
    print(f"Saved ROI files: {roi_count}")
    print(f"Saved mask files: {mask_count}")
    print(f"Elapsed time: {elapsed_minutes:.2f} minutes")
    print(f"Manifest: {manifest_path}")
    print(f"Failure log: {failure_path}")

    if roi_count != len(image_paths) or mask_count != len(image_paths):
        print(
            "WARNING: output count does not match input count. "
            "Review roi_failures.csv before training the Siamese model."
        )


if __name__ == "__main__":
    main()
