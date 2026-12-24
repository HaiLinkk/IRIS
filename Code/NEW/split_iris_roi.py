"""Split generated iris ROIs into train, validation, and test sets.

The split is subject-disjoint: all left/right iris classes belonging to one
person stay in the same split. Files are copied, never moved or deleted.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


SOURCE_ROOT = Path(
    r"E:\IRIS\Dataset\CASIA-Iris-Interval-Processed\ROI_output"
)
OUTPUT_ROOT = Path(
    r"E:\IRIS\Dataset\CASIA-Iris-Interval-ROI-Split"
)

SEED = 42
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


def subject_from_class(class_name: str) -> str:
    match = re.match(r"^(S\d{4})[LR]$", class_name)
    if match is None:
        raise ValueError(f"Unexpected ROI class folder: {class_name}")
    return match.group(1)


def main() -> None:
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(f"ROI source directory does not exist: {SOURCE_ROOT}")

    class_to_images: dict[str, list[Path]] = {}
    subject_to_classes: dict[str, list[str]] = defaultdict(list)

    for class_directory in sorted(path for path in SOURCE_ROOT.iterdir() if path.is_dir()):
        images = sorted(class_directory.glob("*.jpg"))
        if not images:
            continue

        class_name = class_directory.name
        subject = subject_from_class(class_name)
        class_to_images[class_name] = images
        subject_to_classes[subject].append(class_name)

    if not class_to_images:
        raise RuntimeError(f"No ROI JPG files found under {SOURCE_ROOT}")

    subjects = sorted(subject_to_classes)
    random_generator = random.Random(SEED)
    random_generator.shuffle(subjects)

    number_of_subjects = len(subjects)
    number_of_train_subjects = int(number_of_subjects * TRAIN_RATIO)
    number_of_validation_subjects = int(number_of_subjects * VALIDATION_RATIO)

    train_subjects = set(subjects[:number_of_train_subjects])
    validation_subjects = set(
        subjects[
            number_of_train_subjects:
            number_of_train_subjects + number_of_validation_subjects
        ]
    )
    test_subjects = set(
        subjects[number_of_train_subjects + number_of_validation_subjects:]
    )

    assert train_subjects.isdisjoint(validation_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert validation_subjects.isdisjoint(test_subjects)
    assert train_subjects | validation_subjects | test_subjects == set(subjects)

    split_by_subject = {
        **{subject: "train" for subject in train_subjects},
        **{subject: "validation" for subject in validation_subjects},
        **{subject: "test" for subject in test_subjects},
    }

    records: list[dict[str, object]] = []
    split_image_counts: Counter[str] = Counter()
    split_class_names: dict[str, set[str]] = defaultdict(set)
    split_singleton_classes: Counter[str] = Counter()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for class_name, image_paths in sorted(class_to_images.items()):
        subject = subject_from_class(class_name)
        split = split_by_subject[subject]
        destination_directory = OUTPUT_ROOT / split / class_name
        destination_directory.mkdir(parents=True, exist_ok=True)

        split_class_names[split].add(class_name)
        if len(image_paths) < 2:
            split_singleton_classes[split] += 1

        for source_path in image_paths:
            destination_path = destination_directory / source_path.name
            shutil.copy2(source_path, destination_path)
            split_image_counts[split] += 1
            records.append(
                {
                    "image_name": source_path.name,
                    "class": class_name,
                    "subject": subject,
                    "split": split,
                    "source": str(source_path),
                    "destination": str(destination_path),
                    "class_image_count": len(image_paths),
                }
            )

    manifest_path = OUTPUT_ROOT / "recognition_split.csv"
    fieldnames = (
        "image_name",
        "class",
        "subject",
        "split",
        "source",
        "destination",
        "class_image_count",
    )
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "seed": SEED,
        "protocol": "subject_disjoint",
        "ratios": {
            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO,
        },
        "subjects": {
            "total": number_of_subjects,
            "train": len(train_subjects),
            "validation": len(validation_subjects),
            "test": len(test_subjects),
        },
        "classes": {
            "total": len(class_to_images),
            "train": len(split_class_names["train"]),
            "validation": len(split_class_names["validation"]),
            "test": len(split_class_names["test"]),
        },
        "images": {
            "total": len(records),
            "train": split_image_counts["train"],
            "validation": split_image_counts["validation"],
            "test": split_image_counts["test"],
        },
        "singleton_classes": {
            "total": sum(split_singleton_classes.values()),
            "train": split_singleton_classes["train"],
            "validation": split_singleton_classes["validation"],
            "test": split_singleton_classes["test"],
        },
    }

    summary_path = OUTPUT_ROOT / "recognition_split_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    destination_count = len(list(OUTPUT_ROOT.glob("*/*/*.jpg")))
    if destination_count != len(records):
        raise RuntimeError(
            f"Destination count mismatch: expected {len(records)}, got {destination_count}"
        )

    print("Split completed")
    print(f"Protocol: subject-disjoint, seed={SEED}")
    print(
        "Subjects: "
        f"train={len(train_subjects)}, "
        f"validation={len(validation_subjects)}, "
        f"test={len(test_subjects)}"
    )
    print(
        "Classes: "
        f"train={len(split_class_names['train'])}, "
        f"validation={len(split_class_names['validation'])}, "
        f"test={len(split_class_names['test'])}"
    )
    print(
        "Images: "
        f"train={split_image_counts['train']}, "
        f"validation={split_image_counts['validation']}, "
        f"test={split_image_counts['test']}, "
        f"total={destination_count}"
    )
    print(
        "Singleton classes: "
        f"train={split_singleton_classes['train']}, "
        f"validation={split_singleton_classes['validation']}, "
        f"test={split_singleton_classes['test']}"
    )
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")
    print(
        "Note: singleton classes may be used as impostor examples, but they cannot "
        "form distinct-image genuine pairs. The Siamese pair generator must handle this."
    )


if __name__ == "__main__":
    main()
