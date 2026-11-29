import json
from pathlib import Path
import torch
from train import CONFIG, DEVICE, TextGeneratorLSTM
from graph import generate_text


def main():
    tag = CONFIG["project_name"]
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

    print("Модель загружена! Введите начало стиха (или 'exit' для выхода).")
    while True:
        user_prompt = input("\nВаша строчка > ")
        if user_prompt.lower() == "exit":
            break
        result = generate_text(
            model,
            vocab["char_to_idx"],
            vocab["idx_to_char"],
            prompt=user_prompt,
            length=300,
            temperature=0.55,
        )
        print("\n--- Ответ нейросети ---")
        print(result)


if __name__ == "__main__":
    main()