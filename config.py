"""
1. Hafta Yapılandırma Dosyası (YZM209 / MYAZ351)
Kamera Camındaki Yağmur Damlalarının Bulanıklık Haritası Destekli Hafif CNN ile Giderilmesi
Not: 1. hafta adımları (H1) PyTorch veya CUDA gerektirmez; yalnızca OpenCV, NumPy, Scikit-learn ve Matplotlib kullanır.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "dataset_raw"
SPLITS_DIR = BASE_DIR / "splits"
BLUR_CACHE_DIR = BASE_DIR / "blur_maps_cache"
OUTPUT_DIR = BASE_DIR / "outputs"

SEED = 42
IMG_SIZE = 256
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

for d in [SPLITS_DIR, BLUR_CACHE_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
