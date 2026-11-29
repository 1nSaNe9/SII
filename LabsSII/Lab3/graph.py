import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from train import CONFIG, DEVICE, TextGeneratorLSTM


def plot_training_curves(history_file: str, save_path: str):
    with open(history_file, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_ppl = [h["val_perplexity"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, label="Train Loss", color="royalblue", lw=2)
    ax1.plot(epochs, val_loss, label="Validation Loss", color="darkorange", lw=2)
    ax1.set_title("Функция потерь (Cross-Entropy Loss)")
    ax1.set_xlabel("Эпоха")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, val_ppl, label="Validation Perplexity", color="forestgreen", lw=2)
    ax2.set_title("Перплексия модели (чем ниже, тем лучше)")
    ax2.set_xlabel("Эпоха")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def generate_text(
    model,
    char_to_idx,
    idx_to_char,
    prompt: str,
    length: int = 400,
    temperature: float = 0.8,
):
    model.eval()
    input_ids = [char_to_idx[ch] for ch in prompt if ch in char_to_idx]
    if not input_ids:
        raise ValueError("Символы из стартовой фразы не найдены в словаре датасета!")

    x = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

    hidden = None
    if x.size(1) > 1:
        _, hidden = model(x[:, :-1], hidden)
    curr_token = x[:, -1:]

    generated_chars = list(prompt)

    for _ in range(length):
        logits, hidden = model(curr_token, hidden)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        char = idx_to_char[str(next_id.item())]
        generated_chars.append(char)
        curr_token = next_id

    return "".join(generated_chars)


def main():
    tag = CONFIG["project_name"]
    plot_training_curves(f"{tag}_history.json", f"{tag}_curves.png")
    print(f"График обучения сохранен в {tag}_curves.png")

    with open(Path(CONFIG["data_dir"]) / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)

    ckpt_path = Path(CONFIG["checkpoint_dir"]) / f"{tag}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    model = TextGeneratorLSTM(
        vocab_size=ckpt["vocab_size"],
        embed_dim=CONFIG["embed_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    prompt = "Я помню чудное мгновенье:\nПередо мной "
    output_lines = []

    for temp in [0.5, 0.8, 1.1]:
        sample = generate_text(
            model,
            vocab["char_to_idx"],
            vocab["idx_to_char"],
            prompt=prompt,
            length=400,
            temperature=temp,
        )
        block = f"{'=' * 60}\nТЕМПЕРАТУРА ГЕНЕРАЦИИ: {temp}\n{'=' * 60}\n{sample}\n"
        print(block)
        output_lines.append(block)

    with open(f"{tag}_generated_texts.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))
    print(f"Примеры сгенерированных текстов сохранены в {tag}_generated_texts.txt")


if __name__ == "__main__":
    main()