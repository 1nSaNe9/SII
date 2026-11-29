from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data/Nuclei")
OUT_MASKS_DIR = Path("processed_masks")
OUT_MASKS_DIR.mkdir(parents=True, exist_ok=True)
OUT_MANIFEST = Path("seg_manifest.csv")
MAX_SAMPLES = 1200  # Оптимальный объём для обучения U-Net на RTX 4060 за 2-3 минуты


def otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    current_max, threshold = 0.0, 0
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b = 0.0, 0.0

    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > current_max:
            current_max = var_between
            threshold = i
    return threshold


def main():
    all_images = sorted([
        p for p in DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ])
    if not all_images:
        raise FileNotFoundError(f"В папке {DATA_DIR} не найдено изображений!")

    # Берем равномерную выборку из датасета
    if len(all_images) > MAX_SAMPLES:
        step = len(all_images) // MAX_SAMPLES
        all_images = all_images[::step][:MAX_SAMPLES]

    print(f"Подготовка бинарных масок для {len(all_images)} микроскопических снимков...")
    records = []

    for idx, img_path in enumerate(all_images):
        try:
            with Image.open(img_path) as im:
                gray_im = im.convert("L").filter(ImageFilter.GaussianBlur(radius=1.0))
                gray = np.array(gray_im, dtype=np.uint8)

            # Отсеиваем слишком тёмные/пустые кадры без клеток
            if gray.max() < 30:
                continue

            thresh = otsu_threshold(gray)
            mask = (gray > max(thresh, 20)).astype(np.uint8) * 255

            # Проверяем, что доля ядер на снимке адекватная (от 2% до 70% кадра)
            fg_ratio = (mask > 0).mean()
            if not (0.02 <= fg_ratio <= 0.70):
                continue

            mask_name = f"mask_{idx:05d}_{img_path.stem.replace('.', '_')}.png"
            mask_path = OUT_MASKS_DIR / mask_name
            Image.fromarray(mask).save(mask_path)

            records.append({
                "sample_id": f"sample_{idx:05d}",
                "image_path": str(img_path.as_posix()),
                "mask_path": str(mask_path.as_posix()),
            })
        except Exception:
            continue

    df = pd.DataFrame(records)
    print(f"Успешно сформировано валидных пар (снимок + маска): {len(df)}")

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    full_df = pd.concat([
        train_df.assign(subset="train"),
        val_df.assign(subset="val"),
        test_df.assign(subset="test"),
    ], ignore_index=True)
    full_df.to_csv(OUT_MANIFEST, index=False)

    print(
        f"Готово! Файл {OUT_MANIFEST} сохранён: "
        f"Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )


if __name__ == "__main__":
    main()