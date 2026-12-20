"""
Hafif U-Net Mimarisi (3 Kanallı Baseline ve 4 Kanallı Geliştirme ile Birebir Aynı Gövde)
- Conv2d + BatchNorm2d + ReLU çift evrişim blokları
- Derin katmanlarda Dropout2d düzenlileştirme
- Bilinear Upsample + 1x1 Conv2d (dama tahtası / checkerboard yapaylığını önler)
- Global artık (residual) bağlantı: çıkış = clamp(giriş_RGB + öğrenilen_düzeltme, 0, 1)
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32):
        super().__init__()
        c = base_channels  # 32 -> 64 -> 128 -> 256

        self.enc1 = ConvBlock(in_channels, c)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(c, c * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(c * 2, c * 4, dropout=0.10)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(c * 4, c * 8, dropout=0.15)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c * 8, c * 4, kernel_size=1),
        )
        self.dec3 = ConvBlock(c * 8, c * 4, dropout=0.10)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c * 4, c * 2, kernel_size=1),
        )
        self.dec2 = ConvBlock(c * 4, c * 2)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c * 2, c, kernel_size=1),
        )
        self.dec1 = ConvBlock(c * 2, c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_rgb = x[:, :3, :, :]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        residual = self.out_conv(d1)
        return torch.clamp(input_rgb + residual, 0.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for ch in (3, 4):
        m = LightUNet(in_channels=ch, out_channels=3, base_channels=32)
        y = m(torch.randn(1, ch, 256, 256))
        p = count_parameters(m)
        print(f"LightUNet (in_channels={ch}) -> çıkış: {tuple(y.shape)} | parametre: {p:,} ({p * 4 / 1e6:.2f} MB)")
