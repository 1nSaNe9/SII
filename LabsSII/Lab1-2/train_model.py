import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

# --- Конфигурация запуска ---
# Переключатель режима: "baseline" (ЛР1 без аугментаций) или "augmented" (ЛР2 с аугментациями)
EXPERIMENT_MODE = "augmented"

CONFIG = {
    "experiment_mode": EXPERIMENT_MODE,
    "project_tag": f"SceneVision_{EXPERIMENT_MODE}",
    "manifest_file": "dataset_index.csv",
    "image_size": (128, 128),
    "batch_size": 64,
    "epochs": 50,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 10,
    "num_workers": 4,
    "checkpoint_dir": "checkpoints"
}

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SceneDataset(Dataset):
    def __init__(self, data_frame: pd.DataFrame, label_map: dict, transform=None):
        self.image_paths = data_frame["filepath"].tolist()
        self.targets = [label_map[lbl] for lbl in data_frame["category"]]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        target = self.targets[index]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(target, dtype=torch.long)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.residual = (stride != 1) or (in_c != out_c)
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)

        if self.residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + res)


class SceneClassifierNet(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        self.stage1 = ConvBlock(32, 64, stride=2)
        self.stage2 = ConvBlock(64, 128, stride=2)
        self.stage3 = ConvBlock(128, 256, stride=2)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def get_transforms(mode: str, img_size: tuple):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # Для валидации и теста аугментации НИКОГДА не применяются
    eval_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        norm
    ])

    if mode == "baseline":
        train_tf = eval_tf
    elif mode == "augmented":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random")
        ])
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    return {"train": train_tf, "eval": eval_tf}


@torch.no_grad()
def evaluate_pipeline(model, loader):
    model.eval()
    all_targets, all_probs = [], []
    for inputs, labels in loader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    y_pred = y_prob.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")

    return {
        "acc": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc_auc
    }, y_prob, y_true


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Режим эксперимента: {CONFIG['experiment_mode'].upper()}")
    print(f"Используемое устройство: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = pd.read_csv(CONFIG["manifest_file"])
    categories = sorted(df["category"].unique())
    label_to_id = {name: i for i, name in enumerate(categories)}

    transform_pipeline = get_transforms(CONFIG["experiment_mode"], CONFIG["image_size"])

    subsets = {split: df[df["subset"] == split].reset_index(drop=True) for split in ["train", "val", "test"]}
    loaders = {
        "train": DataLoader(
            SceneDataset(subsets["train"], label_to_id, transform_pipeline["train"]),
            batch_size=CONFIG["batch_size"], shuffle=True, pin_memory=True,
            num_workers=CONFIG["num_workers"], persistent_workers=True
        ),
        "val": DataLoader(
            SceneDataset(subsets["val"], label_to_id, transform_pipeline["eval"]),
            batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True,
            num_workers=CONFIG["num_workers"]
        ),
        "test": DataLoader(
            SceneDataset(subsets["test"], label_to_id, transform_pipeline["eval"]),
            batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True,
            num_workers=CONFIG["num_workers"]
        )
    }

    model = SceneClassifierNet(num_classes=len(categories)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    best_score = -1.0
    stagnation_counter = 0
    history = []
    best_weights_path = Path(CONFIG["checkpoint_dir"]) / f"{CONFIG['project_tag']}_best.pt"

    print("Старт процесса обучения...")
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss, total_samples = 0.0, 0

        for batch_imgs, batch_lbls in loaders["train"]:
            batch_imgs = batch_imgs.to(DEVICE, non_blocking=True)
            batch_lbls = batch_lbls.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                outputs = model(batch_imgs)
                loss = loss_fn(outputs, batch_lbls)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * len(batch_lbls)
            total_samples += len(batch_lbls)

        scheduler.step()
        train_loss = running_loss / total_samples

        val_metrics, _, _ = evaluate_pipeline(model, loaders["val"])
        print(f"Эпоха [{epoch:02d}/{CONFIG['epochs']}] | Loss: {train_loss:.4f} | "
              f"Val Acc: {val_metrics['acc']:.4f} | Val F1: {val_metrics['f1']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()}
        })

        if val_metrics["f1"] > best_score:
            best_score = val_metrics["f1"]
            stagnation_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "classes": categories,
                "config": CONFIG
            }, best_weights_path)
        else:
            stagnation_counter += 1
            if stagnation_counter >= CONFIG["patience"]:
                print(f"Ранняя остановка сработала на эпохе {epoch}.")
                break

    with open(f"{CONFIG['project_tag']}_training_log.json", "w") as fp:
        json.dump(history, fp, indent=2)

    # Итоговый тест лучшей модели
    checkpoint = torch.load(best_weights_path)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics, _, _ = evaluate_pipeline(model, loaders["test"])
    print(f"\nРезультаты на тестовой выборке ({CONFIG['experiment_mode']}):")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Сохраняем в общую таблицу для сравнения ЛР1 и ЛР2
    summary_row = {
        "experiment": CONFIG["experiment_mode"],
        "epochs_trained": len(history),
        **{k: round(float(v), 4) for k, v in test_metrics.items()}
    }
    csv_path = "experiments_comparison.csv"
    pd.DataFrame([summary_row]).to_csv(
        csv_path, mode="a", index=False, header=not os.path.exists(csv_path)
    )
    print(f"Сводные метрики добавлены в {csv_path}")


if __name__ == "__main__":
    main()