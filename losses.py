"""
2, 3 ve 4. Hafta Kayıp Fonksiyonları (Tamamı saf PyTorch, ekstra kütüphane gerektirmez)
- CombinedL1MSELoss: 0.80 * L1 + 0.20 * MSE (H2 exp1 ve H3a exp2)
- SobelEdgeLoss: Sabit Sobel X/Y filtreleriyle yatay/düşey gradyan L1 kaybı
- SSIMLoss: 11x11 Gauss pencereli türevlenebilir (1 - SSIM) kaybı
- EdgePreservingLoss: 0.65 * L1 + 0.15 * MSE + 0.10 * SobelEdge + 0.10 * (1 - SSIM) (H3b exp3)
Not: Sayısal kararlılık için kayıplar float32 olarak hesaplanır.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedL1MSELoss(nn.Module):
    def __init__(self, l1_weight: float = 0.80, mse_weight: float = 0.20):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        self.l1_w = l1_weight
        self.mse_w = mse_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        return self.l1_w * self.l1(pred, target) + self.mse_w * self.mse(pred, target)


class SobelEdgeLoss(nn.Module):
    """RGB kanallarına bağımsız Sobel X/Y çekirdeği uygular ve gradyan L1 farkını döndürür."""
    def __init__(self, channels: int = 3):
        super().__init__()
        self.channels = channels
        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    def _grad(self, img: torch.Tensor):
        img_pad = F.pad(img, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(img_pad, self.kx, groups=self.channels)
        gy = F.conv2d(img_pad, self.ky, groups=self.channels)
        return gx, gy

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        px, py = self._grad(pred)
        tx, ty = self._grad(target)
        return 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.repeat(channels, 1, 1, 1).contiguous()


class SSIMLoss(nn.Module):
    """data_range=1.0 için türevlenebilir 1 - SSIM kaybı."""
    def __init__(self, window_size: int = 11, sigma: float = 1.5, channels: int = 3):
        super().__init__()
        self.channels = channels
        self.pad = window_size // 2
        self.register_buffer("window", _gaussian_window(window_size, sigma, channels))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        mu1 = F.conv2d(pred, self.window, padding=self.pad, groups=self.channels)
        mu2 = F.conv2d(target, self.window, padding=self.pad, groups=self.channels)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, self.window, padding=self.pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target * target, self.window, padding=self.pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(pred * target, self.window, padding=self.pad, groups=self.channels) - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / (den + 1e-8)
        return torch.clamp(1.0 - ssim_map.mean(), 0.0, 2.0)


class EdgePreservingLoss(nn.Module):
    """4. Hafta (H3b): L1 + MSE + Sobel Kenar Gradyanı + SSIM bileşik kaybı."""
    def __init__(self, w_l1: float = 0.65, w_mse: float = 0.15, w_edge: float = 0.10, w_ssim: float = 0.10):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        self.edge = SobelEdgeLoss(channels=3)
        self.ssim = SSIMLoss(channels=3)
        self.w_l1 = w_l1
        self.w_mse = w_mse
        self.w_edge = w_edge
        self.w_ssim = w_ssim

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        return (
            self.w_l1 * self.l1(pred, target)
            + self.w_mse * self.mse(pred, target)
            + self.w_edge * self.edge(pred, target)
            + self.w_ssim * self.ssim(pred, target)
        )


if __name__ == "__main__":
    p = torch.rand(2, 3, 256, 256, requires_grad=True)
    t = torch.rand(2, 3, 256, 256)
    for name, fn in [
        ("CombinedL1MSELoss", CombinedL1MSELoss()),
        ("EdgePreservingLoss", EdgePreservingLoss()),
    ]:
        val = fn(p, t)
        val.backward()
        assert math.isfinite(val.item())
        print(f"{name}: {val.item():.4f} (grad kontrolü OK)")
        p.grad = None
