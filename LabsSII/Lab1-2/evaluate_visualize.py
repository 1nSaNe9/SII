import json
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from train_model import (CONFIG, DEVICE, SceneClassifierNet, SceneDataset,
                         evaluate_pipeline, get_transforms)


def visualize_augmentations(df: pd.DataFrame, save_to: str):
    """Показывает 1 исходную картинку и 7 ее аугментированных версий."""
    sample_path = df[df["subset"] == "train"].iloc[10]["filepath"]
    raw_img = Image.open(sample_path).convert("RGB")
    aug_tf = get_transforms("augmented", CONFIG["image_size"])["train"]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()

    # Оригинал
    axes[0].imshow(raw_img.resize(CONFIG["image_size"]))
    axes[0].set_title("Оригинал", fontweight="bold", color="navy")
    axes[0].axis("off")

    # 7 вариантов аугментации
    for i in range(1, 8):
        aug_tensor = aug_tf(raw_img)
        img_np = aug_tensor.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)
        axes[i].imshow(img_np)
        axes[i].set_title(f"Аугментация #{i}")
        axes[i].axis("off")

    fig.suptitle("Примеры работы пайплайна аугментации данных", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


def plot_learning_dynamics(log_path: str, save_to: str):
    with open(log_path, "r") as f:
        data = json.load(f)

    epochs = [item["epoch"] for item in data]
    train_loss = [item["train_loss"] for item in data]
    val_acc = [item["val_acc"] for item in data]
    val_f1 = [item["val_f1"] for item in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, color="royalblue", lw=2, label="Train Loss")
    ax1.set_title(f"Функция потерь ({CONFIG['experiment_mode']})")
    ax1.set_xlabel("Эпоха")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, val_acc, color="darkorange", lw=2, label="Validation Accuracy")
    ax2.plot(epochs, val_f1, color="forestgreen", lw=2, label="Validation F1")
    ax2.set_title(f"Метрики качества ({CONFIG['experiment_mode']})")
    ax2.set_xlabel("Эпоха")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


def plot_confusion(y_true, y_pred, classes, save_to: str):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="left")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(f"Матрица ошибок ({CONFIG['experiment_mode']})", pad=20)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            ax.text(j, i, f"{val:.2f}", va="center", ha="center",
                    color="white" if val > 0.5 else "black", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


def render_sample_grid(dataset, indices, y_true, y_prob, classes, save_to: str, title: str):
    cols = 4
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for ax, idx in zip(axes, indices):
        img_t, _ = dataset[idx]
        img_np = img_t.permute(1, 2, 0).cpu().numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)

        pred_cls = y_prob[idx].argmax()
        conf = y_prob[idx][pred_cls]
        actual_cls = y_true[idx]

        is_match = (pred_cls == actual_cls)
        border_col = "green" if is_match else "crimson"

        ax.imshow(img_np)
        ax.set_title(f"Факт: {classes[actual_cls]}\nПредсказано: {classes[pred_cls]} ({conf:.1%})",
                     fontsize=9, color=border_col, fontweight="bold")
        ax.axis("off")

    for ax in axes[len(indices):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14, y=0.99)
    plt.tight_layout()
    plt.savefig(save_to, dpi=150)
    plt.close()


def main():
    tag = CONFIG["project_tag"]
    weights_path = Path(CONFIG["checkpoint_dir"]) / f"{tag}_best.pt"
    ckpt = torch.load(weights_path)
    classes = ckpt["classes"]

    model = SceneClassifierNet(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    df = pd.read_csv(CONFIG["manifest_file"])
    test_df = df[df["subset"] == "test"].reset_index(drop=True)
    label_to_id = {name: i for i, name in enumerate(classes)}

    eval_tf = get_transforms("baseline", CONFIG["image_size"])["eval"]
    test_ds = SceneDataset(test_df, label_to_id, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False)

    _, probs, y_true = evaluate_pipeline(model, test_loader)
    y_pred = probs.argmax(axis=1)

    # 1. Демонстрация самих аугментаций
    visualize_augmentations(df, f"{tag}_aug_demo.png")

    # 2. График динамики обучения
    plot_learning_dynamics(f"{tag}_training_log.json", f"{tag}_curves.png")

    # 3. Матрица ошибок
    plot_confusion(y_true, y_pred, classes, f"{tag}_confusion_matrix.png")

    # 4. Случайные предсказания
    np.random.seed(42)
    sample_idxs = np.random.choice(len(test_ds), size=12, replace=False)
    render_sample_grid(test_ds, sample_idxs, y_true, probs, classes,
                       f"{tag}_predictions.png", f"Примеры работы модели ({CONFIG['experiment_mode']})")

    # 5. Наиболее грубые ошибки
    mistake_mask = np.where(y_pred != y_true)[0]
    if len(mistake_mask) > 0:
        worst_idxs = mistake_mask[np.argsort(-probs[mistake_mask].max(axis=1))[:12]]
        render_sample_grid(test_ds, worst_idxs, y_true, probs, classes,
                           f"{tag}_worst_mistakes.png", f"Ошибки с высокой уверенностью ({CONFIG['experiment_mode']})")

    print(f"Все графики для режима '{CONFIG['experiment_mode']}' сохранены!")


if __name__ == "__main__":
    main()