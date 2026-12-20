"""
2-4. Hafta Ortak Veri Yükleme ve Artırma Modülü
- 1. haftadaki splits/*.csv ve blur_maps_cache/ dosyalarını doğrudan yeniden kullanır.
- Windows Türkçe/Unicode yollar için güvenli okuma kullanır.
- use_blur_map=False -> 3 kanallı [R, G, B] tensör
- use_blur_map=True  -> 4 kanallı [R, G, B, BlurMap] tensör
- İsteğe bağlı RAM önyükleme ile disk G/Ç darboğazını ortadan kaldırır.
"""
import csv
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def load_or_compute_blur(rain_rgb_u8: np.ndarray, rain_path: str, split_name: str, idx: int) -> np.ndarray:
    """
    1. haftada önbelleğe alınan bulanıklık haritasını yükler.
    Dosya bulunamazsa step2_blur_map_preprocess.compute_blur_map ile yeniden üretir.
    Dönüş: (H, W) uint8 [0, 255]
    """
    stem = Path(rain_path).stem
    cache_path = config.BLUR_CACHE_DIR / f"{split_name}_{idx:04d}_{stem}_blur.png"
    if cache_path.is_file():
        b_u8 = imread_unicode(str(cache_path), cv2.IMREAD_GRAYSCALE)
        if b_u8 is not None:
            if b_u8.shape != (rain_rgb_u8.shape[0], rain_rgb_u8.shape[1]):
                b_u8 = cv2.resize(b_u8, (rain_rgb_u8.shape[1], rain_rgb_u8.shape[0]), interpolation=cv2.INTER_AREA)
            return b_u8

    from step2_blur_map_preprocess import compute_blur_map
    blur_f32 = compute_blur_map(rain_rgb_u8)
    return np.clip(blur_f32 * 255.0, 0, 255).astype(np.uint8)


class RaindropDataset(Dataset):
    def __init__(
        self,
        split_name: str,
        img_size: int = config.IMG_SIZE,
        use_blur_map: bool = False,
        augment: bool = False,
        preload_to_ram: bool = config.PRELOAD_TO_RAM,
    ):
        csv_path = config.SPLITS_DIR / f"{split_name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Bölüm CSV dosyası bulunamadı: {csv_path}")

        with open(csv_path, "r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

        self.split_name = split_name
        self.img_size = img_size
        self.use_blur_map = use_blur_map
        self.augment = augment
        self.preload_to_ram = preload_to_ram
        self.cache = None

        if self.preload_to_ram:
            self.cache = [self._load_item(i) for i in range(len(self.rows))]

    def _load_item(self, idx: int):
        row = self.rows[idx]
        rain_bgr = imread_unicode(row["rain_path"], cv2.IMREAD_COLOR)
        clean_bgr = imread_unicode(row["clean_path"], cv2.IMREAD_COLOR)
        if rain_bgr is None:
            raise ValueError(f"Yağmurlu görüntü okunamadı: {row['rain_path']}")
        if clean_bgr is None:
            raise ValueError(f"Temiz görüntü okunamadı: {row['clean_path']}")

        rain_rgb = cv2.cvtColor(rain_bgr, cv2.COLOR_BGR2RGB)
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

        rain_rgb = cv2.resize(rain_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        clean_rgb = cv2.resize(clean_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if self.use_blur_map:
            blur_u8 = load_or_compute_blur(rain_rgb, row["rain_path"], self.split_name, idx)
            return rain_rgb, clean_rgb, blur_u8
        return rain_rgb, clean_rgb, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        if self.cache is not None:
            rain_rgb, clean_rgb, blur_u8 = self.cache[idx]
            rain_rgb = rain_rgb.copy()
            clean_rgb = clean_rgb.copy()
            blur_u8 = blur_u8.copy() if blur_u8 is not None else None
        else:
            rain_rgb, clean_rgb, blur_u8 = self._load_item(idx)

        # Eşzamanlı veri artırma: RGB, temiz GT ve bulanıklık haritasına BİREBİR uygulanır
        if self.augment:
            if random.random() < 0.5:
                rain_rgb = np.ascontiguousarray(np.fliplr(rain_rgb))
                clean_rgb = np.ascontiguousarray(np.fliplr(clean_rgb))
                if blur_u8 is not None:
                    blur_u8 = np.ascontiguousarray(np.fliplr(blur_u8))
            if random.random() < 0.3:
                k = random.choice([1, 2, 3])
                rain_rgb = np.ascontiguousarray(np.rot90(rain_rgb, k))
                clean_rgb = np.ascontiguousarray(np.rot90(clean_rgb, k))
                if blur_u8 is not None:
                    blur_u8 = np.ascontiguousarray(np.rot90(blur_u8, k))

        rain_f = rain_rgb.astype(np.float32) / 255.0
        clean_f = clean_rgb.astype(np.float32) / 255.0

        if self.use_blur_map:
            blur_f = (blur_u8.astype(np.float32) / 255.0)[..., None]
            inp_f = np.concatenate([rain_f, blur_f], axis=-1)
        else:
            inp_f = rain_f

        inp_t = torch.from_numpy(np.transpose(inp_f, (2, 0, 1)))
        clean_t = torch.from_numpy(np.transpose(clean_f, (2, 0, 1)))
        return inp_t, clean_t
