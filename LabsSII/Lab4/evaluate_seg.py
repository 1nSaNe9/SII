import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train_unet import CONFIG, DEVICE, NucleiSegDataset, UNet


def plot_curves(history_path: str, save_to: str):
    with open(history_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    epochs = [d["epoch"] for d in data]
    train_loss = [d["train_loss"] for d in data]
    val_loss = [d["val_loss"] for d in data]
    val_iou = [d["val_iou"] for d in data]
    val_dice = [d["val_dice"] for d in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, label="Train Loss (BCE+Dice)", color="royalblue", lw=2)
    ax1.plot(epochs, val_loss, label="Val Loss", color="darkorange", lw=2)
    ax1.set_title("Функция потерь при сегментации")
    ax1.set_xlabel("Эпоха")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, val_iou, label="Validation IoU (Jaccard)", color="purple", lw=2)
    ax2.plot(epochs, val_dice, label="Validation Dice Score", color="forestgreen", lw=2)
    ax2.set_title("Качество сегментации (IoU и Dice)")
    ax2.set_xlabel("Эпоха")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


@torch.no_grad()
def visualize_predictions(model, dataset, save_to: str, num_samples: int = 5):
    model.eval()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    np.random.seed(42)
    indices = np.random.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)

    fig, axes = plt.subplots(len(indices), 4, figsize=(14, 3.3 * len(indices)))
    titles = [
        "Исходный снимок",
        "Истинная маска (Ground Truth)",
        "Предсказание U-Net",
        "Наложение маски (Overlay)",
    ]

    for row, idx in enumerate(indices):
        img_t, mask_t = dataset[idx]
        logits = model(img_t.unsqueeze(0).to(DEVICE))
        pred_mask = (torch.sigmoid(logits).squeeze().cpu().numpy() > 0.5).astype(np.float32)

        img_np = img_t.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)
        gt_mask = mask_t.squeeze().numpy()

        overlay = img_np.copy()
        overlay[pred_mask > 0.5] = overlay[pred_mask > 0.5] * 0.5 + np.array([0.0, 1.0, 0.2]) * 0.5

        row_items = [img_np, gt_mask, pred_mask, overlay]
        cmaps = [None, "gray", "gray", None]

        for col in range(4):
            ax = axes[row, col] if len(indices) > 1 else axes[col]
            ax.imshow(row_items[col], cmap=cmaps[col])
            if row == 0:
                ax.set_title(titles[col], fontsize=11, fontweight="bold")
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


def main():
    tag = CONFIG["project_name"]
    plot_curves(f"{tag}_history.json", f"{tag}_curves.png")

    ckpt_path = Path(CONFIG["checkpoint_dir"]) / f"{tag}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    df = pd.read_csv(CONFIG["manifest_file"])
    test_ds = NucleiSegDataset(
        df[df["subset"] == "test"].reset_index(drop=True),
        CONFIG["img_size"],
        augment=False,
    )

    visualize_predictions(model, test_ds, f"{tag}_results.png", num_samples=5)
    print(f"Готово! Графики ({tag}_curves.png) и визуализация масок ({tag}_results.png) сохранены!")


if __name__ == "__main__":
    main()