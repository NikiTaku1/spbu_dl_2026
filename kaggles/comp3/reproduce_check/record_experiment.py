#!/usr/bin/env python3
"""Collect a privacy-conscious project/environment snapshot without running training.

Example:
  python record_experiment.py --source "comp3_custom(2).py" --workdir ./art_work

Writes workdir/experiment_record.json. This script does NOT import the training
script, launch it, train a model, run inference, or execute shell commands.
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(folder):
    """Hash file names relative to a project folder plus file contents."""
    folder = Path(folder)
    if not folder.is_dir():
        return {"present": False, "file_count": 0, "sha256": None}

    digest = hashlib.sha256()
    files = sorted(
        item for item in folder.rglob("*")
        if item.is_file() and item.name != ".extracted"
    )
    for item in files:
        relative_name = item.relative_to(folder).as_posix()
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(item)))

    return {
        "present": True,
        "file_count": len(files),
        "sha256": digest.hexdigest(),
    }


def package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None
    except Exception:
        return None


def literal_assignments(tree):
    """Read simple literal module constants without executing project code."""
    values = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_node = node.value
            if value_node is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    try:
                        values[target.id] = ast.literal_eval(value_node)
                    except (ValueError, TypeError):
                        pass
    return values


def get_split_snapshot(workdir, constants):
    """Reproduce the script's artist-group split using relative paths only."""
    train_dir = workdir / "train"
    mask_dir = workdir / "train_labels"
    if not train_dir.is_dir() or not mask_dir.is_dir():
        return {
            "available": False,
            "reason": "Expected train/ and train_labels/ directories were not both found.",
        }

    images = sorted(train_dir.rglob("*.jpg"))
    missing_masks = []
    groups = {}
    for image_path in images:
        relative = image_path.relative_to(train_dir)
        mask_path = (mask_dir / relative).with_suffix(".png")
        if not mask_path.is_file():
            missing_masks.append(relative.as_posix())
        if len(relative.parts) >= 3:
            group = "/".join(relative.parts[:2])
        else:
            group = relative.as_posix()
        groups.setdefault(group, []).append(relative.as_posix())

    seed = int(constants.get("SEED", 42))
    validation_fraction = 0.15
    shuffled_groups = list(groups)
    random.Random(seed).shuffle(shuffled_groups)

    target_count = int(len(images) * validation_fraction)
    validation_groups = set()
    selected_count = 0
    for group in shuffled_groups:
        if selected_count >= target_count:
            break
        validation_groups.add(group)
        selected_count += len(groups[group])

    train_ids = []
    validation_ids = []
    for image_path in images:
        relative = image_path.relative_to(train_dir)
        if len(relative.parts) >= 3:
            group = "/".join(relative.parts[:2])
        else:
            group = relative.as_posix()
        target = validation_ids if group in validation_groups else train_ids
        target.append(relative.as_posix())

    return {
        "available": True,
        "split_method": "artist/group split matching split_data() in source code",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "image_count": len(images),
        "train_count": len(train_ids),
        "validation_count": len(validation_ids),
        "missing_mask_count": len(missing_masks),
        "missing_mask_ids": missing_masks,
        "train_image_ids": train_ids,
        "validation_image_ids": validation_ids,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Record project code, work-directory data, and relevant environment details."
    )
    parser.add_argument("--source", required=True, help="Path to the training Python file")
    parser.add_argument("--workdir", default="./art_work", help="Project work directory")
    args = parser.parse_args()

    source = Path(args.source)
    workdir = Path(args.workdir)
    if not source.is_file():
        raise FileNotFoundError("Training source file was not found.")

    # Parse source as text only: do not import or execute it.
    source_text = source.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_text, filename=source.name)
    constants = literal_assignments(syntax_tree)

    workdir.mkdir(parents=True, exist_ok=True)

    # Only software packages directly relevant to this training script.
    software = {
        "python_version": sys.version.split()[0],
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "machine_architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "pytorch_version": package_version("torch"),
        "numpy_version": package_version("numpy"),
        "pillow_version": package_version("Pillow"),
        "tqdm_version": package_version("tqdm"),
    }

    # Optional runtime details: import only PyTorch to query its installed
    # runtime/device. No training script is imported and no model is created.
    try:
        import torch
        software["pytorch_cuda_build"] = torch.version.cuda
        software["cuda_available"] = torch.cuda.is_available()
        software["cudnn_version"] = (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available() else None
        )
        software["gpu_devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ]
    except Exception as error:
        software["pytorch_runtime_info_error"] = type(error).__name__

    relevant_constant_names = (
        "SEED", "IMAGE_SIZE", "NUM_CLASSES", "CLASSES", "TRAIN_CLASSES",
        "MEAN", "STD", "EXPECTED_TEST_IMAGES",
    )
    code_configuration = {
        name: constants[name]
        for name in relevant_constant_names
        if name in constants
    }

    work_directory = {
        name: sha256_tree(workdir / name)
        for name in ("train", "train_labels", "test")
    }

    record = {
        "record_type": "project_snapshot_only_no_training_or_inference",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "source_code": {
            "filename": source.name,
            "sha256": sha256_file(source),
            "size_bytes": source.stat().st_size,
        },
        "code_configuration": code_configuration,
        "software_and_system": software,
        "work_directory": work_directory,
        "data_split_preview": get_split_snapshot(workdir, constants),
        "notes": [
            "This is an environment/project snapshot, not a record of a training run.",
            "No training, inference, model loading, or shell command was executed.",
            "Absolute paths, usernames, hostnames, and full installed-package lists are not recorded.",
            "Dataset hashes cover file contents and relative filenames; they do not upload dataset files.",
        ],
    }

    record_path = workdir / "experiment_record.json"
    record_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Snapshot saved as {record_path.name} in the selected work directory.")
    print("Training or inference was NOT run.")
    print(f"Source SHA-256: {record['source_code']['sha256']}")
    for folder, details in work_directory.items():
        count = details["file_count"] if details["present"] else 0
        print(f"{folder}: {'found' if details['present'] else 'not found'} ({count} files)")


if __name__ == "__main__":
    main()
