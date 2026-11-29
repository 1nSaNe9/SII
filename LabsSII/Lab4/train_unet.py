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

# Все кэши строго на диске F
os.environ["TORCH_HOME"] = r"F:\Lab4Sii\torch_cache"

CONFIG = {
    "project_name": "Nuclei_UNet_Seg",
    "manifest_file": "seg_manifest.csv",
    "img_size": (256, 256),
    "batch_size": 16,
    "epochs": 40,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 10,
    "checkpoint_dir": "checkpoints",
}

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True


class NucleiSegDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: tuple, augment: bool = False):
        self.img_paths = df["image_path"].tolist()
        self.mask_paths = df["mask_path"].tolist()
        self.img_size = img_size
        self.augment = augment
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB").resize(self.img_size, Image.BILINEAR)
        mask = Image.open(self.mask_paths[idx]).convert("L").resize(self.img_size, Image.NEAREST)

        # Синхронные пространственные аугментации для изображения и маски
        if self.augment:
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            if np.random.rand() > 0.5:
                k = np.random.choice([Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270])
                img = img.transpose(k)
                mask = mask.transpose(k)

        img_t = self.norm(transforms.ToTensor()(img))
        mask_arr = np.array(mask)
        # Автоматическая бинаризация (поддерживает и маски 0/255, и индексные маски 0/1/2...)
        mask_np = (mask_arr > 0).astype(np.float32)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)  # [1, H, W]
        return img_t, mask_t


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)

        # Decoder + Skip-Connections
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-5
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        dice_score = (2.0 * intersection + smooth) / (
            probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + smooth
        )
        dice_loss = 1.0 - dice_score.mean()
        return 0.5 * bce_loss + 0.5 * dice_loss


@torch.no_grad()
def evaluate_segmentation(model, loader, criterion):
    model.eval()
    total_loss, total_iou, total_dice, n_batches = 0.0, 0.0, 0.0, 0
    smooth = 1e-5

    for imgs, masks in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
            logits = model(imgs)
            loss = criterion(logits, masks)

        preds = (torch.sigmoid(logits) > 0.5).float()

        intersection = (preds * masks).sum(dim=(1, 2, 3))
        union = (preds + masks - preds * masks).sum(dim=(1, 2, 3))
        iou = ((intersection + smooth) / (union + smooth)).mean().item()
        dice = (
            (2.0 * intersection + smooth)
            / (preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + smooth)
        ).mean().item()

        total_loss += loss.item()
        total_iou += iou
        total_dice += dice
        n_batches += 1

    return {
        "loss": total_loss / max(1, n_batches),
        "iou": total_iou / max(1, n_batches),
        "dice": total_dice / max(1, n_batches),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    print(
        f"Устройство обучения: {DEVICE} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})"
    )

    df = pd.read_csv(CONFIG["manifest_file"])
    train_ds = NucleiSegDataset(df[df["subset"] == "train"], CONFIG["img_size"], augment=True)
    val_ds = NucleiSegDataset(df[df["subset"] == "val"], CONFIG["img_size"], augment=False)
    test_ds = NucleiSegDataset(df[df["subset"] == "test"], CONFIG["img_size"], augment=False)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True)

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    best_dice = -1.0
    stagnation = 0
    history = []
    best_ckpt_path = Path(CONFIG["checkpoint_dir"]) / f"{CONFIG['project_name']}_best.pt"

    print("Запуск обучения модели сегментации U-Net на RTX 4060...")
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0

        for imgs, masks in train_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                logits = model(imgs)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate_segmentation(model, val_loader, criterion)

        print(
            f"Эпоха [{epoch:02d}/{CONFIG['epochs']}] | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val IoU: {val_metrics['iou']:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
        })

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            stagnation = 0
            torch.save({"model_state": model.state_dict(), "config": CONFIG}, best_ckpt_path)
        else:
            stagnation += 1
            if stagnation >= CONFIG["patience"]:
                print(f"Ранняя остановка на эпохе {epoch}.")
                break

    with open(f"{CONFIG['project_name']}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(best_ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate_segmentation(model, test_loader, criterion)
    print("\nИтоговые метрики на тестовой выборке:")
    print(f"  Test Loss:          {test_metrics['loss']:.4f}")
    print(f"  Test IoU (Jaccard): {test_metrics['iou']:.4f}")
    print(f"  Test Dice Score:    {test_metrics['dice']:.4f}")


if __name__ == "__main__":
    main()