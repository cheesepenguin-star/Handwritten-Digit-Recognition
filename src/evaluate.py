"""只读加载基线，在相同验证样本上配对比较位置和输入尺度。"""
import csv
import hashlib
import json
import platform
from datetime import datetime
from importlib.metadata import version

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from .dataset import PROJECT_ROOT, get_datasets
from .inference import load_model
from .preprocess import center_image

WEIGHTS = PROJECT_ROOT / "checkpoints" / "mlp_epoch10.pth"
BASELINE_SHA256 = "a1e8b83764b6398b963e9995dc73ac55935d3841efd28d5cd9e858b5aaca864a"
BATCH_SIZE = 64
SEED = 42
THRESHOLD = 0.95


def load_baseline():
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest != BASELINE_SHA256:
        raise ValueError(f"检查点与基线不符，停止复核。当前 SHA-256 为 {digest}")
    return load_model(WEIGHTS).eval(), digest


def validation_data():
    train, val = get_datasets(augment=False, split_seed=SEED)
    if (len(train), len(val)) != (54000, 6000) or not set(train.indices).isdisjoint(val.indices):
        raise ValueError("数据划分数量或交集异常")
    loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    images, labels = zip(*loader)
    return train, val.indices, torch.cat(images), torch.cat(labels)


def training_center(train):
    """按训练索引分块计算均值。原始 uint8 除以 255 等价于此处的 ToTensor。"""
    coord = torch.arange(28, dtype=torch.float32)
    centers = []
    for start in range(0, len(train), 1024):
        a = train.dataset.data[train.indices[start:start + 1024]].float() / 255
        mass = a.sum((1, 2))
        x = (a.sum(1) * coord).sum(1) / mass
        y = (a.sum(2) * coord).sum(1) / mass
        centers.append(torch.stack((x, y), dim=1))
    return torch.cat(centers).mean(0).tolist()


def right_shift(images):
    return TF.affine(images, angle=0, translate=[3, 0], scale=1.0, shear=0, fill=0)


@torch.no_grad()
def probabilities(model, images):
    return torch.cat([model(batch).softmax(dim=1) for batch in images.split(BATCH_SIZE)])


def selective_stats(probs, labels):
    confidence, prediction = probs.max(dim=1)
    accepted = confidence >= THRESHOLD
    n = int(accepted.sum())
    errors = int((accepted & (prediction != labels)).sum())
    return dict(accepted=n, errors=errors, coverage=n / len(labels),
                accuracy=(n - errors) / n if n else None)


def edge_groups(edge, predictions, labels):
    """按平移前右侧三列是否有笔迹分组，组内比较同一批图片。"""
    groups = []
    changed = predictions["original_direct"] != predictions["right3_14"]
    for value in (0, 1):
        mask = edge == value
        total = int(mask.sum())
        row = {"right_edge_ink": value, "total": total,
               "prediction_changed": int((mask & changed).sum())}
        for key in ("original_direct", "right3_direct", "right3_14"):
            correct = int(((predictions[key] == labels) & mask).sum())
            row[key] = {"correct": correct, "accuracy": correct / total if total else None}
        groups.append(row)
    return groups


def compare_pair(original, restored, before, after, labels, edge):
    different = (original != restored).flatten(1).any(1)
    changed = before != after
    good, now_good = before == labels, after == labels
    flags = {
        "right_edge_ink": edge,
        "pixels_different": different,
        "both": edge & different,
        "edge_only": edge & ~different,
        "pixels_only": different & ~edge,
        "prediction_changed": changed,
        "correct_to_wrong": good & ~now_good,
        "wrong_to_correct": ~good & now_good,
        "wrong_to_other_wrong": ~good & ~now_good & changed,
    }
    counts = {key: int(mask.sum()) for key, mask in flags.items()}
    parts = sum(counts[k] for k in ("correct_to_wrong", "wrong_to_correct", "wrong_to_other_wrong"))
    if counts["prediction_changed"] != parts:
        raise ValueError("类别变化的分项与总数不符")
    return flags, counts


@torch.no_grad()
def evaluate():
    model, digest = load_baseline()
    train, indices, images, labels = validation_data()
    # 在右移之前检查将被移出画布的原始非零像素。
    edge = images[:, :, :, -3:].ne(0).flatten(1).any(1)
    shifted = right_shift(images)
    rows = []
    samples = {"mnist_train_index": indices, "label": labels.tolist()}
    predictions = {}
    supplemental = {}
    for name, batch in (("original", images), ("right3", shifted)):
        for target in (None, 13.5, 14):
            inputs = batch if target is None else torch.stack(
                [center_image(img, target=target) for img in batch]
            )
            probs = probabilities(model, inputs)
            pred = probs.argmax(1)
            key = f"{name}_{target if target is not None else 'direct'}"
            predictions[key] = pred
            samples[key] = pred.tolist()
            correct = int((pred == labels).sum())
            rows.append(dict(source=name, target=target, correct=correct,
                             total=len(labels), accuracy=correct / len(labels)))
            if target is None:
                supplemental[name] = selective_stats(probs, labels)
            if name == "right3" and target == 14:
                restored = inputs

    flags, paired = compare_pair(images, restored, predictions["original_direct"],
                                 predictions["right3_14"], labels, edge)
    samples.update({key: mask.int().tolist() for key, mask in flags.items()})
    for name, batch in (("scale255", images * 255), ("inverted", 1 - images)):
        supplemental[name] = selective_stats(probabilities(model, batch), labels)

    summary = {
        "sha256": digest, "device": "cpu", "python": platform.python_version(),
        "packages": {k: version(k) for k in ("torch", "torchvision", "Pillow", "numpy")},
        "split": {"source": "MNIST train", "seed": SEED, "train": len(train),
                  "validation": len(labels), "batch_size": BATCH_SIZE,
                  "shuffle": False, "drop_last": False},
        "transform": "ToTensor [0,1], no augmentation; affine nearest, fill=0, round(target - center)",
        "train_center_xy": training_center(train),
        "conditions": rows, "paired": paired,
        "by_right_edge_ink": edge_groups(edge, predictions, labels),
        "supplemental_threshold": THRESHOLD,
        "supplemental": {k: supplemental[k] for k in ("original", "scale255", "right3", "inverted")},
    }
    return summary, samples


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    summary, samples = evaluate()
    # 每次复核新建目录，避免改写已归档的结果。
    out = PROJECT_ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "samples.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(samples.keys())
        writer.writerows(zip(*samples.values(), strict=True))
    content = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (out / "summary.json").write_text(content + "\n", encoding="utf-8")
    print(content)
    print("输出目录", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
