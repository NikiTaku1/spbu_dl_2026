import argparse
import csv
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
IMAGE_SIZE = 320
NUM_CLASSES = 21

CLASSES = [
    3, 4, 5, 8, 9, 10,
    11, 12, 13, 15, 16, 17
]

TRAIN_CLASSES = CLASSES

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

PAD_COLOR = tuple(round(v * 255) for v in MEAN)

EXPECTED_TEST_IMAGES = 718


def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return device


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def letterbox_image(image, size=IMAGE_SIZE):
    image = image.convert("RGB")

    original_width, original_height = image.size

    scale = min(
        size / original_width,
        size / original_height
    )

    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    left = (size - new_width) // 2
    top = (size - new_height) // 2

    canvas = Image.new(
        "RGB",
        (size, size),
        PAD_COLOR
    )

    canvas.paste(resized, (left, top))

    return canvas, (left, top, new_width, new_height)


def letterbox_mask(mask, box, size=IMAGE_SIZE):
    left, top, new_width, new_height = box

    mask = mask.convert("I")

    resized = mask.resize(
        (new_width, new_height),
        Image.Resampling.NEAREST
    )

    canvas = Image.new("I", (size, size), 255)
    canvas.paste(resized, (left, top))

    return canvas


def normalize_image(image):
    image, box = letterbox_image(image)

    x = np.asarray(image, dtype=np.float32).copy()
    x = torch.from_numpy(x).permute(2, 0, 1) / 255.0

    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)

    x = (x - mean) / std

    return x, box


# ============================================================
# DATA EXTRACTION
# ============================================================

def extract_data(zip_path, root):
    root = Path(root)

    if (root / ".extracted").exists():
        print("Dataset already extracted.")
        return

    root.mkdir(parents=True, exist_ok=True)

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path) as archive:
        base = root.resolve()

        for item in tqdm(archive.infolist()):
            target = (root / item.filename).resolve()

            if target != base and base not in target.parents:
                raise ValueError(f"Unsafe ZIP path: {item.filename}")

            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)

                with archive.open(item) as src:
                    with open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    (root / ".extracted").touch()


# ============================================================
# DATASET DISCOVERY AND SPLITTING
# ============================================================

def get_pairs(root):
    root = Path(root)

    image_dir = root / "train"
    mask_dir = root / "train_labels"

    pairs = []

    for img in sorted(image_dir.rglob("*.jpg")):
        rel = img.relative_to(image_dir)
        mask = (mask_dir / rel).with_suffix(".png")

        if not mask.exists():
            raise FileNotFoundError(
                f"Missing mask for {img}\nExpected: {mask}"
            )

        pairs.append((img, mask))

    if not pairs:
        raise RuntimeError("No training images found.")

    return pairs


def get_artist(path, train_dir):
    rel = path.relative_to(train_dir)

    if len(rel.parts) >= 3:
        return "/".join(rel.parts[:2])

    return str(rel)


def split_data(pairs, root, val_fraction=0.15):
    groups = {}

    for pair in pairs:
        artist = get_artist(pair[0], root / "train")
        groups.setdefault(artist, []).append(pair)

    artists = list(groups.keys())

    rng = random.Random(SEED)
    rng.shuffle(artists)

    target = int(len(pairs) * val_fraction)

    val_artists = set()
    count = 0

    for artist in artists:
        if count >= target:
            break

        val_artists.add(artist)
        count += len(groups[artist])

    train_pairs = [
        p for p in pairs
        if get_artist(p[0], root / "train") not in val_artists
    ]

    val_pairs = [
        p for p in pairs
        if get_artist(p[0], root / "train") in val_artists
    ]

    return train_pairs, val_pairs


# ============================================================
# DATASET
# ============================================================

class PaintingDataset(Dataset):

    def __init__(self, pairs, train=False):
        self.pairs = pairs
        self.train = train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        image, box = letterbox_image(image)
        mask = letterbox_mask(mask, box)

        if self.train:

            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)

            if random.random() < 0.2:
                image = ImageOps.flip(image)
                mask = ImageOps.flip(mask)

            if random.random() < 0.8:
                image = ImageEnhance.Color(image).enhance(
                    random.uniform(0.7, 1.3)
                )

                image = ImageEnhance.Contrast(image).enhance(
                    random.uniform(0.8, 1.2)
                )

                image = ImageEnhance.Brightness(image).enhance(
                    random.uniform(0.8, 1.2)
                )

        x = np.asarray(image, dtype=np.float32).copy()
        x = torch.from_numpy(x).permute(2, 0, 1) / 255.0

        mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)

        x = (x - mean) / std

        y = torch.from_numpy(
            np.asarray(mask, dtype=np.int64).copy()
        )

        allowed = (y == 255)

        for c in [0] + CLASSES:
            allowed |= (y == c)

        if not allowed.all():
            bad = torch.unique(y[~allowed]).tolist()
            raise ValueError(
                f"Unexpected mask labels {bad}: {mask_path}"
            )

        return x, y


# ============================================================
# MODEL: SCRATCH RESIDUAL U-NET + ASPP
# ============================================================

class ConvNormAct(nn.Module):

    def __init__(self, in_ch, out_ch, kernel_size=3,
                 stride=1, dilation=1):
        super().__init__()

        padding = dilation * (kernel_size // 2)

        groups = min(8, out_ch)
        while out_ch % groups:
            groups -= 1

        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False
            ),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=False),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        groups = min(8, out_ch)
        while out_ch % groups:
            groups -= 1

        self.conv1 = ConvNormAct(in_ch, out_ch, 3, stride)

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
        )

        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, 1,
                    stride=stride,
                    bias=False
                ),
                nn.GroupNorm(groups, out_ch),
            )
        )

        self.act = nn.SiLU(inplace=False)

    def forward(self, x):
        return self.act(
            self.conv2(self.conv1(x)) + self.skip(x)
        )


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling for multi-scale context."""

    def __init__(self, channels, out_ch):
        super().__init__()

        branch_ch = max(out_ch // 4, 32)

        self.branches = nn.ModuleList([
            ConvNormAct(channels, branch_ch, 1),
            ConvNormAct(channels, branch_ch, 3, dilation=2),
            ConvNormAct(channels, branch_ch, 3, dilation=4),
            ConvNormAct(channels, branch_ch, 3, dilation=6),
        ])

        self.project = ConvNormAct(branch_ch * 4, out_ch, 1)

    def forward(self, x):
        features = [branch(x) for branch in self.branches]
        return self.project(torch.cat(features, dim=1))


class DecoderBlock(nn.Module):

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()

        self.block = nn.Sequential(
            ConvNormAct(in_ch + skip_ch, out_ch, 3),
            ResidualBlock(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return self.block(torch.cat([x, skip], dim=1))


class ScratchUNet(nn.Module):
    """Residual U-Net inspired model with ASPP bottleneck, trained from random initialization."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.stem = nn.Sequential(
            ConvNormAct(3, 32, 3, 2),
            ResidualBlock(32, 32)
        )

        self.enc1 = ResidualBlock(32, 64, 2)
        self.enc2 = ResidualBlock(64, 128, 2)
        self.enc3 = ResidualBlock(128, 256, 2)
        self.enc4 = ResidualBlock(256, 384, 2)

        self.context = ASPP(384, 384)

        self.dec3 = DecoderBlock(384, 256, 256)
        self.dec2 = DecoderBlock(256, 128, 128)
        self.dec1 = DecoderBlock(128, 64, 96)
        self.dec0 = DecoderBlock(96, 32, 64)

        self.head = nn.Sequential(
            ConvNormAct(64, 64),
            nn.Conv2d(64, num_classes, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        output_size = x.shape[-2:]

        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        z = self.context(self.enc4(s3))

        z = self.dec3(z, s3)
        z = self.dec2(z, s2)
        z = self.dec1(z, s1)
        z = self.dec0(z, s0)

        logits = self.head(z)

        logits = F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=False
        )

        return {"out": logits}


def build_model(pretrained=False):
    return ScratchUNet(num_classes=NUM_CLASSES)


def set_batchnorm_eval(model):
    # The architecture uses GroupNorm instead of BatchNorm.
    return None

# ============================================================
# LOSS FUNCTIONS
# ============================================================

def dice_loss(logits, target):
    probs = torch.softmax(logits, dim=1)

    valid = (target != 255).float()

    losses = []

    for c in TRAIN_CLASSES:
        p = probs[:, c] * valid
        t = (target == c).float() * valid

        intersection = (p * t).sum((1, 2))

        denominator = (
            p.sum((1, 2)) +
            t.sum((1, 2))
        )

        dice = (
            2.0 * intersection + 1.0
        ) / (
            denominator + 1.0
        )

        losses.append(1.0 - dice.mean())

    return torch.stack(losses).mean()



def segmentation_loss_components(logits, target):
    """
    Deterministic cross-entropy and Dice loss.
    Avoids CUDA's nondeterministic nll_loss2d implementation.
    """
    # Compute log probabilities.
    log_probs = F.log_softmax(logits, dim=1)

    # Ignore void pixels (label 255).
    valid = target != 255

    # gather() cannot use 255 as a class index.
    safe_target = target.masked_fill(~valid, 0)

    # Select the log probability of each target class.
    pixel_loss = -log_probs.gather(
        dim=1,
        index=safe_target.unsqueeze(1)
    ).squeeze(1)

    # Mean over valid pixels only.
    pixel_loss = pixel_loss * valid.float()

    ce = pixel_loss.sum() / valid.sum().clamp_min(1)

    # Dice loss.
    dl = dice_loss(logits, target)

    total = 0.65 * ce + 0.35 * dl

    return total, ce, dl

# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, loader, device):
    model.eval()

    scores = {c: [] for c in CLASSES}
    positive_images = {c: 0 for c in CLASSES}
    ground_truth_pixels = {c: 0 for c in CLASSES}

    for x, y in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)["out"]

        probs = torch.softmax(logits, dim=1)

        pred = probs.argmax(dim=1)

        for c in CLASSES:
            for i in range(y.shape[0]):

                valid = y[i] != 255

                p = (pred[i] == c) & valid
                t = (y[i] == c) & valid

                gt_pixels = t.sum().item()

                if gt_pixels > 0:
                    positive_images[c] += 1
                    ground_truth_pixels[c] += int(gt_pixels)

                denominator = (
                    p.sum().item() +
                    t.sum().item()
                )

                if denominator == 0:
                    dice = 1.0
                else:
                    intersection = (p & t).sum().item()
                    dice = 2.0 * intersection / denominator

                scores[c].append(dice)

    per_class = {
        c: float(np.mean(scores[c]))
        for c in CLASSES
    }

    overall = float(np.mean(list(per_class.values())))

    details = {
        c: {
            "dice": per_class[c],
            "positive_images": positive_images[c],
            "ground_truth_pixels": ground_truth_pixels[c],
        }
        for c in CLASSES
    }

    return overall, details


# ============================================================
# TRAINING
# ============================================================

def train_model(
    root,
    workdir,
    epochs=20,
    batch_size=4,
    lr=3e-4
):
    device = get_device()

    root = Path(root)
    workdir = Path(workdir)

    workdir.mkdir(
        parents=True,
        exist_ok=True
    )

    pairs = get_pairs(root)

    train_pairs, val_pairs = split_data(
        pairs,
        root
    )

    print("Total images:", len(pairs))
    print("Train:", len(train_pairs))
    print("Validation:", len(val_pairs))
    print("Training classes:", CLASSES)

    train_ds = PaintingDataset(
        train_pairs,
        train=True
    )

    val_ds = PaintingDataset(
        val_pairs,
        train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(SEED + 1)
    )

    # No pretrained weights.
    model = build_model(pretrained=False).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    # Full precision, no mixed precision.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False
    )

    best_score = -1.0
    patience = 5
    stale = 0

    best_path = workdir / "best_model.pth"

    for epoch in range(epochs):

        model.train()

        set_batchnorm_eval(model)

        running_total = 0.0
        running_ce = 0.0
        running_dice = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for step, (x, y) in enumerate(progress):

            x = x.to(
                device,
                non_blocking=True
            )

            y = y.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)["out"]

            total_loss, ce, dl = (
                segmentation_loss_components(
                    logits,
                    y
                )
            )

            scaler.scale(total_loss).backward()

            scaler.step(optimizer)
            scaler.update()

            running_total += total_loss.item()
            running_ce += ce.item()
            running_dice += dl.item()

            n = step + 1

            progress.set_postfix(
                total=f"{running_total / n:.4f}",
                CE=f"{running_ce / n:.4f}",
                Dice=f"{running_dice / n:.4f}"
            )

        scheduler.step()

        score, details = validate(
            model,
            val_loader,
            device
        )

        print(f"\nEpoch {epoch + 1}")
        print(f"Validation Dice: {score:.5f}")

        print("\nPer-class validation results:")

        for c in CLASSES:
            d = details[c]

            print(
                f"Class {c:2d}: "
                f"Dice={d['dice']:.5f} | "
                f"positive images={d['positive_images']} | "
                f"GT pixels={d['ground_truth_pixels']}"
            )

        if score > best_score:

            best_score = score
            stale = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "score": best_score,
                    "classes": CLASSES,
                    "preprocessing": "letterbox",
                    "architecture": "ScratchUNet-ASPP-v1",
                    "seed": SEED,
                    "deterministic": True,
                },
                best_path
            )

            print("\nSaved best model.")

        else:
            stale += 1

            print(
                f"No improvement. "
                f"Early-stopping counter: {stale}/{patience}"
            )

            if stale >= patience:
                print("Early stopping.")
                break

    print("\nBest validation score:", best_score)
    print("Checkpoint:", best_path)

    return best_path

# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def predict_probs(
    model,
    x,
    box,
    original_size,
    device,
    tta=True
):
    model.eval()

    x = x.unsqueeze(0).to(device)

    logits = model(x)["out"]
    probs = torch.softmax(logits, dim=1)

    # Horizontal flip test-time augmentation.
    if tta:
        flipped = torch.flip(x, dims=[3])

        logits_flip = model(flipped)["out"]

        probs_flip = torch.softmax(
            torch.flip(logits_flip, dims=[3]),
            dim=1
        )

        probs = (probs + probs_flip) / 2.0

    left, top, new_width, new_height = box

    # Remove padding.
    probs = probs[
        :,
        :,
        top:top + new_height,
        left:left + new_width
    ]

    original_width, original_height = original_size

    # Restore original image dimensions.
    probs = F.interpolate(
        probs,
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=False
    )

    return probs[0].cpu().numpy()


# ============================================================
# RLE ENCODING
# ============================================================

def rle_encode(mask):
    """
    Column-major RLE, 1-based indexing.
    Empty masks are represented by '-'.
    """

    pixels = np.asarray(
        mask,
        dtype=np.uint8
    ).flatten(order="F")

    if pixels.sum() == 0:
        return "-"

    pixels = np.concatenate(
        [[0], pixels, [0]]
    )

    runs = np.where(
        pixels[1:] != pixels[:-1]
    )[0] + 1

    runs[1::2] -= runs[::2]

    return " ".join(
        map(str, runs.tolist())
    )


# ============================================================
# SUBMISSION GENERATION
# ============================================================

def generate_submission(
    root,
    workdir,
    checkpoint,
    tta=True
):
    device = get_device()

    root = Path(root)
    workdir = Path(workdir)

    try:
        ckpt = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        ckpt = torch.load(
            checkpoint,
            map_location="cpu"
        )

    if ckpt.get("architecture") != "ScratchUNet-ASPP-v1":
        raise RuntimeError(
            "Checkpoint is not from ScratchUNet-ASPP-v1. "
            "Retrain first."
        )

    if ckpt.get("preprocessing") != "letterbox":
        raise RuntimeError(
            "Checkpoint preprocessing mismatch. Retrain first."
        )

    model = build_model(pretrained=False)

    model.load_state_dict(
        ckpt["model"],
        strict=True
    )

    model.to(device).eval()

    test_dir = root / "test"

    images = sorted(
        test_dir.rglob("*.jpg")
    )

    print("Test images:", len(images))

    if len(images) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_IMAGES} test images, "
            f"found {len(images)}"
        )

    output = workdir / "submission.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Id",
            "EncodedPixel"
        ])

        for path in tqdm(
            images,
            desc="Inference"
        ):
            rel = path.relative_to(
                test_dir
            ).with_suffix("")

            image = Image.open(path).convert("RGB")

            original_size = image.size

            x, box = normalize_image(image)

            probs = predict_probs(
                model,
                x,
                box,
                original_size,
                device,
                tta
            )

            # Mutually exclusive semantic segmentation.
            prediction = probs.argmax(axis=0)

            for c in CLASSES:

                mask = prediction == c

                row_id = f"{rel.as_posix()}_{c}"

                encoded = rle_encode(mask)

                writer.writerow([
                    row_id,
                    encoded
                ])

    validate_submission(
        output,
        test_dir
    )

    print("\nSubmission saved:", output)

    return output


# ============================================================
# SUBMISSION VALIDATION
# ============================================================

def validate_submission(csv_path, test_dir):

    test_images = sorted(
        Path(test_dir).rglob("*.jpg")
    )

    expected_ids = {
        f"{p.relative_to(test_dir).with_suffix('').as_posix()}_{c}"
        for p in test_images
        for c in CLASSES
    }

    with open(
        csv_path,
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        assert reader.fieldnames == [
            "Id",
            "EncodedPixel"
        ]

        rows = list(reader)

    actual_image_count = len(test_images)

    assert actual_image_count == EXPECTED_TEST_IMAGES, (
        f"Expected {EXPECTED_TEST_IMAGES} test images, "
        f"found {actual_image_count}"
    )

    expected_rows = EXPECTED_TEST_IMAGES * len(CLASSES)

    assert len(rows) == expected_rows, (
        f"Expected {expected_rows} rows, got {len(rows)}"
    )

    actual_ids = [
        row["Id"]
        for row in rows
    ]

    assert len(set(actual_ids)) == len(actual_ids), (
        "Duplicate IDs found."
    )

    assert set(actual_ids) == expected_ids, (
        "Submission IDs do not match test image/class pairs."
    )

    for row in rows:

        enc = row["EncodedPixel"]

        assert enc is not None, (
            f"Null EncodedPixel for {row['Id']}"
        )

        assert enc != "", (
            f"Blank EncodedPixel for {row['Id']}"
        )

        if enc == "-":
            continue

        try:
            values = list(
                map(int, enc.split())
            )
        except ValueError:
            raise AssertionError(
                f"Non-integer RLE value for {row['Id']}"
            )

        assert len(values) % 2 == 0, (
            f"Malformed RLE for {row['Id']}"
        )

        assert all(v > 0 for v in values), (
            f"Non-positive RLE value for {row['Id']}"
        )

    empty_masks = sum(
        row["EncodedPixel"] == "-"
        for row in rows
    )

    print("\nSubmission validation PASSED.")
    print("Test images:", actual_image_count)
    print("Rows:", len(rows))
    print("Empty masks encoded as '-':", empty_masks)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--zip",
        type=str,
        default=None
    )

    parser.add_argument(
        "--workdir",
        type=str,
        default="./art_work"
    )

    parser.add_argument(
        "--mode",
        choices=["all", "train", "predict"],
        default="all"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--no-tta",
        action="store_true"
    )

    args = parser.parse_args()

    seed_everything()

    root = Path(args.workdir)

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.zip:
        extract_data(
            args.zip,
            root
        )

    checkpoint = root / "best_model.pth"

    if args.mode in ["all", "train"]:

        train_model(
            root,
            root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )

    if args.mode in ["all", "predict"]:

        if not checkpoint.exists():
            raise FileNotFoundError(
                "best_model.pth not found. Train first."
            )

        generate_submission(
            root,
            root,
            checkpoint,
            tta=not args.no_tta
        )


if __name__ == "__main__":
    main()