"""
1. Hafta - Adım 2: Bulanıklık Haritası (Blur Map) Ön-İşleme ve 4 Kanallı Tensör Doğrulama
Kullanılan Klasik Görüntü İşleme Adımları:
  1) RGB -> Gri Ton dönüşümü ve Gauss gürültü azaltma
  2) 15x15 pencere ile Yerel Laplasyen varyans haritası (odak bulanıklığı tespiti)
  3) Sobel kenar büyüklüğü ve eliptik morfolojik işlemler (Açma, Kapama, Morfolojik Gradyan)
  4) 4 kanallı [R, G, B, BlurMap] float32 tensör üretimi, bütünlük kontrolü ve görsel doğrulama
"""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import config


def compute_blur_map(rgb_uint8: np.ndarray, window_size: int = 15) -> np.ndarray:
    """
    RGB uint8 görüntüden [0, 1] aralığında float32 yağmur damlası bulanıklık haritası üretir.
    Yüksek değerler yerel odak kaybının (bulanık damla adaylarının) güçlü olduğu bölgeleri gösterir.
    """
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0)

    # Yerel Laplasyen Varyans Haritası: Var(L) = E[L^2] - (E[L])^2
    lap = cv2.Laplacian(gray_smooth, cv2.CV_32F, ksize=3)
    mean_lap = cv2.boxFilter(lap, cv2.CV_32F, (window_size, window_size))
    mean_lap_sq = cv2.boxFilter(lap * lap, cv2.CV_32F, (window_size, window_size))
    local_var = np.maximum(mean_lap_sq - mean_lap * mean_lap, 0.0)

    log_var = np.log1p(local_var * 100.0)
    v_min, v_max = float(log_var.min()), float(log_var.max())
    sharpness_map = (log_var - v_min) / (v_max - v_min + 1e-8)
    raw_blur = 1.0 - sharpness_map

    # Sobel kenar büyüklüğü (damla kırılma sınırlarını yakalamak için)
    sobel_x = cv2.Sobel(gray_smooth, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_smooth, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    sobel_norm = sobel_mag / (float(sobel_mag.max()) + 1e-8)

    # Morfolojik işlemler (Açma -> küçük parazitleri sil, Kapama -> damla boşluklarını doldur)
    blur_u8 = np.clip(raw_blur * 255.0, 0, 255).astype(np.uint8)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    opened = cv2.morphologyEx(blur_u8, cv2.MORPH_OPEN, kernel_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    morph_grad = cv2.morphologyEx(closed, cv2.MORPH_GRADIENT, kernel_grad)

    closed_f = closed.astype(np.float32) / 255.0
    grad_f = morph_grad.astype(np.float32) / 255.0
    combined = 0.75 * closed_f + 0.15 * grad_f + 0.10 * sobel_norm

    combined = cv2.GaussianBlur(combined, (5, 5), 0)
    c_min, c_max = float(combined.min()), float(combined.max())
    blur_map = (combined - c_min) / (c_max - c_min + 1e-8)
    return blur_map.astype(np.float32)


def build_4ch_tensor(rain_path: str, img_size: int = config.IMG_SIZE) -> np.ndarray:
    """
    Görüntüyü okur, yeniden boyutlandırır ve (4, H, W) boyutunda float32 tensör döndürür.
    Kanallar: [R, G, B, BlurMap], tüm değerler [0.0, 1.0].
    """
    bgr = cv2.imread(rain_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Görüntü okunamadı: {rain_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)

    blur_map = compute_blur_map(rgb_resized)
    rgb_norm = rgb_resized.astype(np.float32) / 255.0

    tensor_4ch = np.concatenate([rgb_norm, blur_map[..., None]], axis=-1)
    tensor_4ch = np.transpose(tensor_4ch, (2, 0, 1)).astype(np.float32)
    return tensor_4ch


def verify_all_splits():
    sample_vis = []
    total_checked = 0
    errors = 0
    split_counts = {}

    for split_name in ["train", "val", "test"]:
        csv_path = config.SPLITS_DIR / f"{split_name}.csv"
        if not csv_path.is_file():
            print(f"[Uyarı] {csv_path} bulunamadı. Önce step1_split_dataset.py çalıştırın.")
            return

        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        split_counts[split_name] = len(rows)

        for idx, row in enumerate(rows):
            try:
                t4 = build_4ch_tensor(row["rain_path"], config.IMG_SIZE)
                assert t4.shape == (4, config.IMG_SIZE, config.IMG_SIZE), f"Hatalı boyut: {t4.shape}"
                assert t4.dtype == np.float32, f"Hatalı dtype: {t4.dtype}"
                assert np.isfinite(t4).all(), "NaN veya Inf değer tespit edildi!"
                assert t4.min() >= 0.0 and t4.max() <= 1.0, f"Aralık dışı değer: [{t4.min()}, {t4.max()}]"

                cache_name = f"{split_name}_{idx:04d}_{Path(row['rain_path']).stem}_blur.png"
                blur_u8 = np.clip(t4[3] * 255.0, 0, 255).astype(np.uint8)
                cv2.imwrite(str(config.BLUR_CACHE_DIR / cache_name), blur_u8)

                if split_name == "val" and len(sample_vis) < 3:
                    clean_bgr = cv2.imread(row["clean_path"], cv2.IMREAD_COLOR)
                    clean_rgb = cv2.resize(
                        cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB),
                        (config.IMG_SIZE, config.IMG_SIZE),
                        interpolation=cv2.INTER_AREA,
                    )
                    sample_vis.append((t4, clean_rgb, Path(row["rain_path"]).name))

                total_checked += 1
            except Exception as exc:
                errors += 1
                print(f"[HATA] {row['rain_path']}: {exc}")

    report = {
        "tensor_shape": [4, config.IMG_SIZE, config.IMG_SIZE],
        "dtype": "float32",
        "value_range": [0.0, 1.0],
        "split_counts": split_counts,
        "total_verified": total_checked,
        "error_count": errors,
    }
    report_path = config.OUTPUT_DIR / "week1_verification_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Doğrulama tamamlandı -> Kontrol edilen: {total_checked}, Hata sayısı: {errors}")
    print(f"Doğrulama özeti kaydedildi: {report_path}")

    if sample_vis:
        fig, axes = plt.subplots(len(sample_vis), 4, figsize=(14, 3.6 * len(sample_vis)))
        if len(sample_vis) == 1:
            axes = np.expand_dims(axes, axis=0)

        titles = ["Yağmurlu RGB Giriş", "Temiz Referans (GT)", "Bulanıklık Haritası (4. Kanal)", "Üst Üste Bindirme"]
        for r, (t4, clean_rgb, fname) in enumerate(sample_vis):
            rgb_img = np.transpose(t4[:3], (1, 2, 0))
            bmap = t4[3]
            heatmap = cv2.applyColorMap((bmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            overlay = np.clip(0.65 * rgb_img + 0.35 * heatmap, 0.0, 1.0)

            panels = [rgb_img, clean_rgb / 255.0, bmap, overlay]
            for c, panel in enumerate(panels):
                ax = axes[r, c]
                if c == 2:
                    ax.imshow(panel, cmap="inferno", vmin=0, vmax=1)
                else:
                    ax.imshow(panel)
                if r == 0:
                    ax.set_title(titles[c], fontsize=11, fontweight="bold")
                if c == 0:
                    ax.set_ylabel(fname, fontsize=9)
                ax.axis("off")

        plt.tight_layout()
        out_fig = config.OUTPUT_DIR / "week1_blur_map_verification.png"
        plt.savefig(out_fig, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Görsel doğrulama figürü kaydedildi: {out_fig}")


if __name__ == "__main__":
    verify_all_splits()
