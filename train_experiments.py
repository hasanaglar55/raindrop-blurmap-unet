"""
2, 3 ve 4. Hafta Kontrollü Ablation Eğitim Betiği
Deneyler:
  exp1 (2. Hafta - H2) : 3 Kanal Ham RGB         + (0.80 L1 + 0.20 MSE)
  exp2 (3. Hafta - H3a): 4 Kanal RGB + Blur Map  + (0.80 L1 + 0.20 MSE)
  exp3 (4. Hafta - H3b): 4 Kanal RGB + Blur Map  + (0.65 L1 + 0.15 MSE + 0.10 Sobel + 0.10 SSIM)

Güncelleme (GTX 1650 Ti / TU117 uyumluluğu):
  - Varsayılan hassasiyet saf FP32'dir (AMP/FP16 kapalı).
    GTX 16xx serisinde Tensor Core olmadığı için FP16 autocast hem taşma/NaN
    sorununa (BatchNorm istatistiklerini bozarak) hem de ciddi yavaşlamaya yol açar.
  - Tensor Core'lu GPU'larda (ör. Colab T4) istenirse --amp ile açılabilir.
  - NaN/Inf durumunda epoch bitmesini beklemeden ilk hatalı batch'te durur ve
    giriş/tahmin/hedef aralıklarını yazdırır.
  - Eğitim ve doğrulama süreleri ile tepe VRAM kullanımı ayrı ayrı raporlanır.

Kullanım:
  python train_experiments.py --exp exp1
  python train_experiments.py --exp exp2
  python train_experiments.py --exp exp3
  python train_experiments.py --exp all
"""
import argparse
from contextlib import nullcontext
import csv
import json
import math
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

import config
from dataset_utils import RaindropDataset
from model_unet import LightUNet, count_parameters
from losses import CombinedL1MSELoss, EdgePreservingLoss


EXPERIMENTS = {
    "exp1": {
        "name": "exp1_rgb_baseline",
        "label": "2. Hafta - Baseline (3K RGB + L1/MSE)",
        "in_channels": 3,
        "use_blur_map": False,
        "loss_type": "l1_mse",
    },
    "exp2": {
        "name": "exp2_4ch_l1mse",
        "label": "3. Hafta - 4K RGB+BlurMap (L1/MSE)",
        "in_channels": 4,
        "use_blur_map": True,
        "loss_type": "l1_mse",
    },
    "exp3": {
        "name": "exp3_4ch_edge",
        "label": "4. Hafta - 4K RGB+BlurMap (Kenar Koruyucu)",
        "in_channels": 4,
        "use_blur_map": True,
        "loss_type": "edge_preserving",
    },
}


def seed_everything(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_amp_helpers(use_amp: bool):
    if not use_amp:
        return None, nullcontext
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=True)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=True)
    return scaler, autocast_fn


def make_criterion(loss_type: str, device: torch.device):
    if loss_type == "l1_mse":
        w_l1, w_mse = config.L1_MSE_WEIGHTS
        return CombinedL1MSELoss(l1_weight=w_l1, mse_weight=w_mse).to(device)
    if loss_type == "edge_preserving":
        w_l1, w_mse, w_edge, w_ssim = config.EDGE_LOSS_WEIGHTS
        return EdgePreservingLoss(w_l1=w_l1, w_mse=w_mse, w_edge=w_edge, w_ssim=w_ssim).to(device)
    raise ValueError(f"Bilinmeyen loss_type: {loss_type}")


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    psnr_list, ssim_list = [], []

    for inp, clean in loader:
        inp, clean = inp.to(device, non_blocking=True), clean.to(device, non_blocking=True)
        pred = model(inp)
        loss = criterion(pred.float(), clean.float())
        if not math.isfinite(loss.item()):
            return float("nan"), float("nan"), float("nan")
        total_loss += loss.item() * inp.size(0)

        pred_np = np.clip(pred.cpu().permute(0, 2, 3, 1).numpy(), 0.0, 1.0)
        clean_np = np.clip(clean.cpu().permute(0, 2, 3, 1).numpy(), 0.0, 1.0)
        for p_img, c_img in zip(pred_np, clean_np):
            psnr_list.append(compute_psnr(c_img, p_img, data_range=1.0))
            ssim_list.append(compute_ssim(c_img, p_img, data_range=1.0, channel_axis=2))

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, float(np.mean(psnr_list)), float(np.mean(ssim_list))


def _tensor_stats(name: str, t: torch.Tensor) -> str:
    t_f = t.detach().float()
    finite = bool(torch.isfinite(t_f).all().item())
    if finite:
        return f"{name}[min={t_f.min().item():.4f}, max={t_f.max().item():.4f}, sonlu=True]"
    return f"{name}[NaN={int(torch.isnan(t_f).sum().item())}, Inf={int(torch.isinf(t_f).sum().item())}]"


def run_experiment(exp_key: str, epochs: int, batch_size: int, lr: float, preload: bool, use_amp: bool):
    cfg = EXPERIMENTS[exp_key]
    exp_name = cfg["name"]
    seed_everything(config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    print("\n" + "=" * 72)
    print(f"BAŞLATILIYOR: {cfg['label']} ({exp_name})")
    print(
        f"Cihaz: {device} | Hassasiyet: {'AMP (FP16)' if use_amp else 'FP32'} | "
        f"Epochs: {epochs} | Batch: {batch_size} | LR: {lr}"
    )
    print("=" * 72)

    train_ds = RaindropDataset(
        "train",
        img_size=config.IMG_SIZE,
        use_blur_map=cfg["use_blur_map"],
        augment=True,
        preload_to_ram=preload,
    )
    val_ds = RaindropDataset(
        "val",
        img_size=config.IMG_SIZE,
        use_blur_map=cfg["use_blur_map"],
        augment=False,
        preload_to_ram=preload,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_mem,
    )

    model = LightUNet(
        in_channels=cfg["in_channels"],
        out_channels=3,
        base_channels=config.BASE_CHANNELS,
    ).to(device)
    params = count_parameters(model)
    print(f"Eğitilebilir parametre sayısı: {params:,}")

    criterion = make_criterion(cfg["loss_type"], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler, autocast_fn = make_amp_helpers(use_amp)

    ckpt_path = config.CHECKPOINT_DIR / f"{exp_name}_best.pth"
    best_psnr = -1.0
    best_ssim = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        tr_t0 = time.time()
        model.train()
        running_loss = 0.0

        for step_idx, (inp, clean) in enumerate(train_loader, start=1):
            inp = inp.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast_fn():
                pred = model(inp)
            loss = criterion(pred.float(), clean.float())

            if not math.isfinite(loss.item()):
                msg = (
                    f"[HATA] {exp_key} Ep {epoch} Batch {step_idx}: kayıp sonlu değil ({loss.item()})! "
                    f"{_tensor_stats('inp', inp)} | {_tensor_stats('pred', pred)} | {_tensor_stats('clean', clean)}"
                )
                raise RuntimeError(msg)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRAD_CLIP)
                optimizer.step()

            running_loss += loss.item() * inp.size(0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tr_sec = time.time() - tr_t0

        val_t0 = time.time()
        train_loss = running_loss / len(train_ds)
        val_loss, val_psnr, val_ssim = evaluate_loader(model, val_loader, criterion, device)
        val_sec = time.time() - val_t0

        if not (math.isfinite(val_loss) and math.isfinite(val_psnr) and math.isfinite(val_ssim)):
            raise RuntimeError(
                f"[HATA] {exp_key} Ep {epoch}: doğrulama metriği sonlu değil "
                f"(ValLoss={val_loss}, PSNR={val_psnr}, SSIM={val_ssim})."
            )

        scheduler.step(val_psnr)

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = tr_sec + val_sec
        vram_info = ""
        if device.type == "cuda" and epoch == 1:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            vram_info = f" | Tepe VRAM: {peak_gb:.2f} GB"

        print(
            f"[{exp_key}] Ep {epoch:02d}/{epochs} ({elapsed:.1f}s: tr {tr_sec:.1f}s / val {val_sec:.1f}s) | "
            f"LR: {lr_now:.1e} | TrLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
            f"Val PSNR: {val_psnr:.2f} dB | Val SSIM: {val_ssim:.4f}{vram_info}"
        )

        history.append({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_psnr": round(val_psnr, 4),
            "val_ssim": round(val_ssim, 5),
        })

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_ssim = val_ssim
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> En iyi ağırlık kaydedildi ({ckpt_path.name}, Val PSNR: {best_psnr:.2f} dB)")
        else:
            no_improve += 1
            if no_improve >= config.EARLY_STOP_PATIENCE:
                print(f"  -> Erken durdurma ({config.EARLY_STOP_PATIENCE} epoch iyileşme yok).")
                break

    total_sec = time.time() - t_start
    log_csv = config.OUTPUT_DIR / f"{exp_name}_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    best_meta = {
        "exp_key": exp_key,
        "exp_name": exp_name,
        "label": cfg["label"],
        "in_channels": cfg["in_channels"],
        "loss_type": cfg["loss_type"],
        "parameters": params,
        "precision": "AMP_FP16" if use_amp else "FP32",
        "seed": config.SEED,
        "img_size": config.IMG_SIZE,
        "batch_size": batch_size,
        "lr_init": lr,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_psnr_db": round(best_psnr, 3),
        "best_val_ssim": round(best_ssim, 4),
        "train_duration_sec": round(total_sec, 1),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    meta_path = config.OUTPUT_DIR / f"{exp_name}_best_val.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2, ensure_ascii=False)

    print(
        f"TAMAMLANDI: {exp_name} | En iyi Ep {best_epoch} | "
        f"Val PSNR: {best_psnr:.2f} dB | Val SSIM: {best_ssim:.4f} | Süre: {total_sec:.1f}s"
    )

    del model, optimizer, scheduler, scaler, train_loader, val_loader, train_ds, val_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Hafta 2, 3 ve 4 U-Net Deney Çalıştırıcısı")
    parser.add_argument("--exp", choices=["exp1", "exp2", "exp3", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--amp", action="store_true", help="FP16 AMP aç (sadece Tensor Core'lu GPU'lar için)")
    parser.add_argument("--no-preload", action="store_true", help="Görüntüleri RAM'e önyükleme")
    args = parser.parse_args()

    keys = ["exp1", "exp2", "exp3"] if args.exp == "all" else [args.exp]
    for k in keys:
        run_experiment(
            k,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            preload=not args.no_preload,
            use_amp=args.amp,
        )


if __name__ == "__main__":
    main()
