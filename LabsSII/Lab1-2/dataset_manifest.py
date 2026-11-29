import os
import glob
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_DIR = Path("../data")
MANIFEST_OUT = Path("dataset_index.csv")


def scan_and_build_manifest(data_root: Path):
    records = []

    # train директория содержит подпапки классов
    train_pattern = str(data_root / "seg_train" / "seg_train" / "*" / "*")
    test_pattern = str(data_root / "seg_test" / "seg_test" / "*" / "*")

    all_files = glob.glob(train_pattern) + glob.glob(test_pattern)
    print(f"Найдено файлов для проверки: {len(all_files)}")

    for path_str in all_files:
        p = Path(path_str)
        if p.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label = p.parent.name
        records.append({
            "filepath": str(p.as_posix()),
            "category": label
        })

    df = pd.DataFrame(records)
    print(f"Распределение классов:\n{df['category'].value_counts()}")

    # Разбивка на Train (70%), Val (15%), Test (15%)
    train_df, holdout_df = train_test_split(
        df, test_size=0.30, stratify=df["category"], random_state=42
    )
    val_df, test_df = train_test_split(
        holdout_df, test_size=0.50, stratify=holdout_df["category"], random_state=42
    )

    train_df["subset"] = "train"
    val_df["subset"] = "val"
    test_df["subset"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined.to_csv(MANIFEST_OUT, index=False)
    print(f"Готово! Манифест сохранен в {MANIFEST_OUT}. Всего сэмплов: {len(combined)}")


if __name__ == "__main__":
    scan_and_build_manifest(RAW_DIR)