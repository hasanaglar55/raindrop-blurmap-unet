"""
1. Hafta - Adım 1: DeRaindrop Veri Setini Eşleştirme ve %70 / %15 / %15 Bölme
Kullanım:
  DeRaindrop klasörlerini (train, test_a, test_b veya doğrudan data/ ve gt/)
  'dataset_raw/' klasörüne yerleştirdikten sonra bu betiği çalıştırın.
"""
import csv
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import config

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def find_image_pairs(raw_dir: Path):
    """
    dataset_raw altındaki tüm 'data' (yağmurlu) ve 'gt' (temiz) klasörlerini tarar
    ve (rain_path, clean_path) çiftlerini eşleştirir.
    """
    pairs = []
    data_dirs = [p for p in raw_dir.rglob("data") if p.is_dir()]
    if not data_dirs:
        raise FileNotFoundError(
            f"'{raw_dir}' altında 'data' klasörü bulunamadı. "
            "DeRaindrop veri setini 'dataset_raw/' içine çıkarın."
        )

    for data_dir in sorted(data_dirs):
        gt_dir = data_dir.parent / "gt"
        if not gt_dir.is_dir():
            print(f"[Uyarı] '{data_dir}' için karşılık gelen 'gt' klasörü yok, atlanıyor.")
            continue

        for rain_path in sorted(data_dir.iterdir()):
            if rain_path.suffix.lower() not in IMAGE_EXTS:
                continue

            stem = rain_path.stem
            candidates = []
            if "_rain" in stem:
                clean_stem = stem.replace("_rain", "_clean")
                candidates.extend([
                    gt_dir / f"{clean_stem}{rain_path.suffix}",
                    gt_dir / f"{clean_stem}.png",
                    gt_dir / f"{clean_stem}.jpg",
                ])
            candidates.append(gt_dir / rain_path.name)

            matched_gt = next((c for c in candidates if c.is_file()), None)
            if matched_gt is not None:
                pairs.append((str(rain_path.resolve()), str(matched_gt.resolve())))

    return pairs


def save_split_csv(pairs, csv_path: Path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rain_path", "clean_path"])
        writer.writerows(pairs)


def main():
    pairs = find_image_pairs(config.RAW_DATA_DIR)
    total = len(pairs)
    if total == 0:
        raise RuntimeError("Hiç yağmurlu/temiz görüntü çifti eşleştirilemedi!")

    train_pairs, temp_pairs = train_test_split(
        pairs,
        test_size=(1.0 - config.TRAIN_RATIO),
        random_state=config.SEED,
        shuffle=True,
    )
    val_relative = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_pairs, test_pairs = train_test_split(
        temp_pairs,
        test_size=(1.0 - val_relative),
        random_state=config.SEED,
        shuffle=True,
    )

    save_split_csv(train_pairs, config.SPLITS_DIR / "train.csv")
    save_split_csv(val_pairs, config.SPLITS_DIR / "val.csv")
    save_split_csv(test_pairs, config.SPLITS_DIR / "test.csv")

    summary = {
        "seed": config.SEED,
        "total_pairs": total,
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "test_count": len(test_pairs),
        "train_ratio_pct": round(100.0 * len(train_pairs) / total, 2),
        "val_ratio_pct": round(100.0 * len(val_pairs) / total, 2),
        "test_ratio_pct": round(100.0 * len(test_pairs) / total, 2),
    }

    summary_path = config.OUTPUT_DIR / "week1_split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Toplam eşleştirilen görüntü çifti: {total}")
    print(f"Eğitim (Train - %70):    {len(train_pairs)} çift -> splits/train.csv")
    print(f"Doğrulama (Val - %15):   {len(val_pairs)} çift -> splits/val.csv")
    print(f"Test (Test - %15):       {len(test_pairs)} çift -> splits/test.csv")
    print(f"Özet kaydedildi:         {summary_path}")


if __name__ == "__main__":
    main()
