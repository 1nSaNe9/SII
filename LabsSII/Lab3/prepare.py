import json
from pathlib import Path
import numpy as np

POEMS_DIR = Path("../data/poems")
OUT_DIR = Path("../processed_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_dataset():
    txt_files = sorted(POEMS_DIR.rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"В папке {POEMS_DIR} не найдено .txt файлов! Проверьте путь распаковки."
        )

    print(f"Найдено текстовых файлов в poems: {len(txt_files)}")

    texts = []
    for file_path in txt_files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="cp1251", errors="ignore")
        texts.append(content.strip())

    full_text = "\n\n".join(texts)
    print(f"Общий объем корпуса: {len(full_text):,} символов")

    chars = sorted(list(set(full_text)))
    vocab_size = len(chars)
    print(f"Размер словаря (уникальных символов): {vocab_size}")

    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}

    encoded = np.array([char_to_idx[ch] for ch in full_text], dtype=np.int32)

    # Разбивка на Train (90%) и Validation (10%)
    split_idx = int(len(encoded) * 0.9)
    train_ids = encoded[:split_idx]
    val_ids = encoded[split_idx:]

    np.save(OUT_DIR / "train_ids.npy", train_ids)
    np.save(OUT_DIR / "val_ids.npy", val_ids)

    with open(OUT_DIR / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size": vocab_size,
                "char_to_idx": char_to_idx,
                "idx_to_char": {str(k): v for k, v in idx_to_char.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"Готово! Данные сохранены в {OUT_DIR}: train={len(train_ids):,}, val={len(val_ids):,}"
    )


if __name__ == "__main__":
    build_dataset()