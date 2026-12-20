"""
Proje Yapılandırma Dosyası (YZM209 / MYAZ351) - 1, 2, 3 ve 4. Haftalar
Kamera Camındaki Yağmur Damlalarının Bulanıklık Haritası Destekli Hafif CNN ile Giderilmesi
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "dataset_raw"
SPLITS_DIR = BASE_DIR / "splits"
BLUR_CACHE_DIR = BASE_DIR / "blur_maps_cache"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_DIR = BASE_DIR / "outputs"

# Veri bölümü ve görüntü ayarları (1. hafta ile birebir aynı)
SEED = 42
IMG_SIZE = 256
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Eğitim hiperparametreleri (4 GB VRAM GPU / Windows uyumlu)
BATCH_SIZE = 8
NUM_WORKERS = 0         # Windows/Spyder multiprocessing hatalarını önlemek için 0
EPOCHS = 50
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 12
BASE_CHANNELS = 32      # LightUNet: 32 -> 64 -> 128 -> 256 (~1.80M parametre)
GRAD_CLIP = 1.0         # AMP/FP16 eğitimde ani gradyan sıçramalarını önler
PRELOAD_TO_RAM = True   # 256x256 görüntüleri RAM'e önyükler (~260 MB), epoch süresini kısaltır

# Kayıp ağırlıkları
L1_MSE_WEIGHTS = (0.80, 0.20)                       # exp1 (H2) ve exp2 (H3a)
EDGE_LOSS_WEIGHTS = (0.65, 0.15, 0.10, 0.10)        # exp3 (H3b): L1, MSE, Sobel, SSIM

for d in [SPLITS_DIR, BLUR_CACHE_DIR, CHECKPOINT_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
