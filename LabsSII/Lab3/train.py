import os
import json
import math
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Все кэши и чекпоинты строго на диске F
os.environ["TORCH_HOME"] = r"F:\Lab3_TextGen\torch_cache"

CONFIG = {
    "project_name": "RusPoetry_LSTM_Gen",
    "data_dir": "processed_data",
    "checkpoint_dir": "checkpoints",
    "seq_length": 128,      # Длина контекста (символов за шаг)
    "batch_size": 128,
    "embed_dim": 128,       # Размерность эмбеддингов символов
    "hidden_dim": 512,      # Размер скрытого слоя LSTM
    "num_layers": 2,        # Количество слоев LSTM
    "dropout": 0.3,
    "epochs": 25,
    "lr": 2e-3,
    "patience": 5,
}

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TextSequenceDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, seq_len: int):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len
        self.indices = list(range(0, len(self.data) - seq_len - 1, seq_len // 2))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y


class TextGeneratorLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        out = self.dropout(out)
        logits = self.fc(out)
        return logits, hidden


@torch.no_grad()
def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss, total_batches = 0.0, 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / max(1, total_batches)
    perplexity = math.exp(min(avg_loss, 20))
    return avg_loss, perplexity


def main():
    torch.manual_seed(42)
    print(
        f"Устройство обучения: {DEVICE} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})"
    )

    data_dir = Path(CONFIG["data_dir"])
    with open(data_dir / "vocab.json", "r", encoding="utf-8") as f:
        vocab_info = json.load(f)

    vocab_size = vocab_info["vocab_size"]
    train_ids = np.load(data_dir / "train_ids.npy")
    val_ids = np.load(data_dir / "val_ids.npy")

    train_ds = TextSequenceDataset(train_ids, CONFIG["seq_length"])
    val_ds = TextSequenceDataset(val_ids, CONFIG["seq_length"])

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"], shuffle=True, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True
    )

    model = TextGeneratorLSTM(
        vocab_size=vocab_size,
        embed_dim=CONFIG["embed_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    best_val_loss = float("inf")
    stagnation = 0
    history = []
    best_ckpt_path = (
        Path(CONFIG["checkpoint_dir"]) / f"{CONFIG['project_name']}_best.pt"
    )

    print("Запуск обучения языковой модели...")
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                logits, _ = model(x)
                loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))

            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        val_loss, val_ppl = evaluate_model(model, val_loader, criterion)
        scheduler.step(val_loss)

        print(
            f"Эпоха [{epoch:02d}/{CONFIG['epochs']}] | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Perplexity: {val_ppl:.2f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stagnation = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": CONFIG,
                    "vocab_size": vocab_size,
                },
                best_ckpt_path,
            )
        else:
            stagnation += 1
            if stagnation >= CONFIG["patience"]:
                print(f"Ранняя остановка на эпохе {epoch}.")
                break

    with open(f"{CONFIG['project_name']}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(
        f"\nОбучение завершено! Лучший Val Loss: {best_val_loss:.4f} "
        f"(Perplexity: {math.exp(best_val_loss):.2f})"
    )


if __name__ == "__main__":
    main()