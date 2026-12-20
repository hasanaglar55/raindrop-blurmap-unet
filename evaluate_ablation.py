"""
2, 3 ve 4. Hafta Toplu Test Seti Değerlendirmesi ve Kontrollü Ablation Analizi
Üretilen çıktılar:
  - outputs/week2_3_4_ablation_comparison.json
  - outputs/week2_3_4_summary_table.csv
  - outputs/week2_3_4_ablation_curves.png
  - outputs/week2_baseline_visual.png
  - outputs/week2_3_4_visual_grid.png
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from skimage.color import rgb2lab, deltaE_cie76

import config
from dataset_utils import RaindropDataset
from model_unet import LightUNet, count_parameters
from train_experiments import EXPERIMENTS


def load_model_weights(model: torch.nn.Module, ckpt_path, device):
    try:
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)


@torch.no_grad()
def evaluate_single_experiment(exp_key: str, device: torch.device, sample_indices):
    cfg = EXPERIMENTS[exp_key]
    exp_name = cfg["name"]
    ckpt_path = config.CHECKPOINT_DIR / f"{exp_name}_best.pth"
    if not ckpt_path.is_file():
        print(f"[Uyarı] Ağırlık dosyası bulunamadı, atlanıyor: {ckpt_path}")
        return None, {}

    test_ds = RaindropDataset(
        "test",
        img_size=config.IMG_SIZE,
        use_blur_map=cfg["use_blur_map"],
        augment=False,
        preload_to_ram=False,
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    model = LightUNet(in_channels=cfg["in_channels"], out_channels=3, base_channels=config.BASE_CHANNELS).to(device)
    load_model_weights(model, ckpt_path, device)
    model.eval()

    # Warm-up (GPU saat hızı kararlılığı için)
    dummy = torch.zeros(1, cfg["in_channels"], config.IMG_SIZE, config.IMG_SIZE, device=device)
    for _ in range(10):
        _ = model(dummy)

    psnr_list, ssim_list, mse_list, delta_e_list, infer_ms_list = [], [], [], [], []
    saved_preds = {}

    for idx, (inp, clean) in enumerate(test_loader):
        inp = inp.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms_list.append((time.perf_counter() - t0) * 1000.0)

        p_img = pred[0].cpu().permute(1, 2, 0).numpy()
        c_img = clean[0].permute(1, 2, 0).numpy()

        p_val = compute_psnr(c_img, p_img, data_range=1.0)
        s_val = compute_ssim(c_img, p_img, data_range=1.0, channel_axis=2)
        psnr_list.append(p_val)
        ssim_list.append(s_val)
        mse_list.append(float(np.mean((c_img - p_img) ** 2)))
        delta_e_list.append(float(np.mean(deltaE_cie76(rgb2lab(c_img), rgb2lab(p_img)))))

        if idx in sample_indices:
            saved_preds[idx] = (p_img, p_val, s_val)

    params = count_parameters(model)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    metrics = {
        "exp_key": exp_key,
        "exp_name": exp_name,
        "label": cfg["label"],
        "in_channels": cfg["in_channels"],
        "loss_type": cfg["loss_type"],
        "parameters": params,
        "model_size_mb": round(size_mb, 2),
        "test_psnr_db": round(float(np.mean(psnr_list)), 3),
        "test_ssim": round(float(np.mean(ssim_list)), 4),
        "test_mse": round(float(np.mean(mse_list)), 6),
        "test_lab_delta_e": round(float(np.mean(delta_e_list)), 2),
        "avg_inference_ms": round(float(np.mean(infer_ms_list)), 2),
    }

    meta_path = config.OUTPUT_DIR / f"{exp_name}_best_val.json"
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        metrics["best_epoch"] = meta.get("best_epoch")
        metrics["epochs_run"] = meta.get("epochs_run")
        metrics["train_duration_sec"] = meta.get("train_duration_sec")

    return metrics, saved_preds


def plot_ablation_curves(available_keys):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    colors = {"exp1": "tab:blue", "exp2": "tab:orange", "exp3": "tab:green"}

    for k in available_keys:
        cfg = EXPERIMENTS[k]
        log_path = config.OUTPUT_DIR / f"{cfg['name']}_log.csv"
        if not log_path.is_file():
            continue
        with open(log_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) for r in rows]
        val_loss = [float(r["val_loss"]) for r in rows]
        val_psnr = [float(r["val_psnr"]) for r in rows]
        val_ssim = [float(r["val_ssim"]) for r in rows]

        c = colors[k]
        axes[0].plot(ep, val_loss, label=cfg["label"], color=c, linewidth=1.8)
        axes[1].plot(ep, val_psnr, label=cfg["label"], color=c, linewidth=1.8)
        axes[2].plot(ep, val_ssim, label=cfg["label"], color=c, linewidth=1.8)

    axes[0].set_title("Doğrulama Kaybı (Kendi Kaybına Göre)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)

    axes[1].axhline(25.0, color="red", linestyle="--", linewidth=1.2, label="H2 Eşik (25 dB)")
    axes[1].set_title("Doğrulama PSNR (dB)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    axes[2].axhline(0.80, color="red", linestyle="--", linewidth=1.2, label="H2 Eşik (0.80)")
    axes[2].set_title("Doğrulama SSIM", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), fontsize=9)
    plt.tight_layout()
    out_path = config.OUTPUT_DIR / "week2_3_4_ablation_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Eğitim eğrileri kaydedildi: {out_path}")


def plot_visual_grids(sample_indices, raw_samples, preds_by_exp, available_keys):
    if "exp1" in preds_by_exp:
        fig, axes = plt.subplots(len(sample_indices), 3, figsize=(11, 3.3 * len(sample_indices)))
        if len(sample_indices) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, idx in enumerate(sample_indices):
            rain_rgb, _, clean_rgb, r_p, r_s = raw_samples[idx]
            p_img, p_val, s_val = preds_by_exp["exp1"][idx]
            axes[r, 0].imshow(rain_rgb)
            axes[r, 1].imshow(p_img)
            axes[r, 2].imshow(clean_rgb)
            if r == 0:
                axes[r, 0].set_title("Yağmurlu Giriş", fontweight="bold")
                axes[r, 1].set_title("Exp1: 3K Baseline", fontweight="bold")
                axes[r, 2].set_title("Temiz Referans (GT)", fontweight="bold")
            axes[r, 0].set_xlabel(f"PSNR: {r_p:.2f} | SSIM: {r_s:.3f}", fontsize=8.5)
            axes[r, 1].set_xlabel(f"PSNR: {p_val:.2f} | SSIM: {s_val:.3f}", fontsize=8.5)
            for c in range(3):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
        plt.tight_layout()
        p_out = config.OUTPUT_DIR / "week2_baseline_visual.png"
        plt.savefig(p_out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"2. hafta görseli kaydedildi: {p_out}")

    col_titles = ["Yağmurlu RGB", "Bulanıklık (4K)"] + [
        {"exp1": "Exp1 (3K RGB)", "exp2": "Exp2 (4K L1+MSE)", "exp3": "Exp3 (4K+Kenar)"}[k]
        for k in available_keys
    ] + ["Temiz GT"]
    n_cols = len(col_titles)
    fig, axes = plt.subplots(len(sample_indices), n_cols, figsize=(3.1 * n_cols, 3.1 * len(sample_indices)))
    if len(sample_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, idx in enumerate(sample_indices):
        rain_rgb, blur_2d, clean_rgb, r_p, r_s = raw_samples[idx]
        axes[r, 0].imshow(rain_rgb)
        axes[r, 0].set_xlabel(f"{r_p:.2f} dB / {r_s:.3f}", fontsize=8)
        axes[r, 1].imshow(blur_2d, cmap="inferno", vmin=0, vmax=1)
        for ci, k in enumerate(available_keys):
            p_img, p_val, s_val = preds_by_exp[k][idx]
            axes[r, 2 + ci].imshow(p_img)
            axes[r, 2 + ci].set_xlabel(f"{p_val:.2f} dB / {s_val:.3f}", fontsize=8)
        axes[r, -1].imshow(clean_rgb)

        for c in range(n_cols):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    out_grid = config.OUTPUT_DIR / "week2_3_4_visual_grid.png"
    plt.savefig(out_grid, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Toplu görsel karşılaştırma kaydedildi: {out_grid}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Değerlendirme cihazı: {device}")

    test_ds_4ch = RaindropDataset("test", img_size=config.IMG_SIZE, use_blur_map=True, augment=False, preload_to_ram=False)
    n_test = len(test_ds_4ch)
    sample_indices = sorted(set(np.linspace(0, n_test - 1, min(4, n_test), dtype=int).tolist()))

    raw_psnr, raw_ssim, raw_mse, raw_de = [], [], [], []
    raw_samples = {}
    for idx in range(n_test):
        inp4, clean = test_ds_4ch[idx]
        r_img = inp4[:3].permute(1, 2, 0).numpy()
        b_map = inp4[3].numpy()
        c_img = clean.permute(1, 2, 0).numpy()

        p_val = compute_psnr(c_img, r_img, data_range=1.0)
        s_val = compute_ssim(c_img, r_img, data_range=1.0, channel_axis=2)
        raw_psnr.append(p_val)
        raw_ssim.append(s_val)
        raw_mse.append(float(np.mean((c_img - r_img) ** 2)))
        raw_de.append(float(np.mean(deltaE_cie76(rgb2lab(c_img), rgb2lab(r_img)))))
        if idx in sample_indices:
            raw_samples[idx] = (r_img, b_map, c_img, p_val, s_val)

    raw_metrics = {
        "test_samples": n_test,
        "raw_input_psnr_db": round(float(np.mean(raw_psnr)), 3),
        "raw_input_ssim": round(float(np.mean(raw_ssim)), 4),
        "raw_input_mse": round(float(np.mean(raw_mse)), 6),
        "raw_input_lab_delta_e": round(float(np.mean(raw_de)), 2),
    }

    results = {}
    preds_by_exp = {}
    available_keys = []
    for k in ["exp1", "exp2", "exp3"]:
        m, sp = evaluate_single_experiment(k, device, sample_indices)
        if m is not None:
            results[k] = m
            preds_by_exp[k] = sp
            available_keys.append(k)

    if "exp1" in results:
        b_psnr = results["exp1"]["test_psnr_db"]
        b_ssim = results["exp1"]["test_ssim"]
        for k in available_keys:
            results[k]["delta_psnr_vs_exp1"] = round(results[k]["test_psnr_db"] - b_psnr, 3)
            results[k]["delta_ssim_vs_exp1"] = round(results[k]["test_ssim"] - b_ssim, 4)

    checks = {}
    if "exp1" in results:
        checks["H2_baseline_psnr_ge_25"] = results["exp1"]["test_psnr_db"] >= 25.0
        checks["H2_baseline_ssim_ge_080"] = results["exp1"]["test_ssim"] >= 0.80
    if "exp3" in results and "exp1" in results:
        checks["H3_exp3_delta_psnr_ge_1"] = results["exp3"]["delta_psnr_vs_exp1"] >= 1.0
        checks["H3_exp3_delta_ssim_ge_002"] = results["exp3"]["delta_ssim_vs_exp1"] >= 0.02
        checks["H4_preview_infer_lt_50ms"] = results["exp3"]["avg_inference_ms"] < 50.0

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "raw_input": raw_metrics,
        "experiments": results,
        "target_checks": checks,
    }

    out_json = config.OUTPUT_DIR / "week2_3_4_ablation_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    out_csv = config.OUTPUT_DIR / "week2_3_4_summary_table.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Kanal", "Parametre", "Boyut(MB)", "PSNR(dB)", "dPSNR", "SSIM", "dSSIM", "MSE", "Lab_dE", "Hiz(ms)"])
        writer.writerow(["Ham Yağmurlu Giriş", 3, "-", "-", raw_metrics["raw_input_psnr_db"], "-", raw_metrics["raw_input_ssim"], "-", raw_metrics["raw_input_mse"], raw_metrics["raw_input_lab_delta_e"], "-"])
        for k in available_keys:
            m = results[k]
            writer.writerow([
                m["label"], m["in_channels"], m["parameters"], m["model_size_mb"],
                m["test_psnr_db"], m.get("delta_psnr_vs_exp1", "-"),
                m["test_ssim"], m.get("delta_ssim_vs_exp1", "-"),
                m["test_mse"], m["test_lab_delta_e"], m["avg_inference_ms"],
            ])

    print("\n=== HAFTA 2-3-4 TEST SETİ ABLATION SONUÇLARI ===")
    print(f"Test görüntü sayısı: {n_test} | Cihaz: {report['gpu_name']}")
    print(f"Ham Giriş -> PSNR: {raw_metrics['raw_input_psnr_db']} dB | SSIM: {raw_metrics['raw_input_ssim']} | MSE: {raw_metrics['raw_input_mse']} | dE: {raw_metrics['raw_input_lab_delta_e']}")
    for k in available_keys:
        m = results[k]
        print(
            f"{m['label']} -> PSNR: {m['test_psnr_db']} dB (Δ={m.get('delta_psnr_vs_exp1', 0):+.3f}) | "
            f"SSIM: {m['test_ssim']} (Δ={m.get('delta_ssim_vs_exp1', 0):+.4f}) | "
            f"MSE: {m['test_mse']} | dE: {m['test_lab_delta_e']} | {m['avg_inference_ms']} ms | {m['parameters']:,} param"
        )
    print(f"Hedef kontrolleri: {checks}")
    print(f"JSON: {out_json}\nCSV:  {out_csv}")

    if available_keys:
        plot_ablation_curves(available_keys)
        plot_visual_grids(sample_indices, raw_samples, preds_by_exp, available_keys)


if __name__ == "__main__":
    main()
