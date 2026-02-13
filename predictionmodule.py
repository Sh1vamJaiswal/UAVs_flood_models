import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pytorch_ssim import SSIM  # SSIM loss

# --- Basic building blocks ---
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = ConvBNReLU(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)
        return self.conv(x)

# --- Main Network ---
class SaliencyNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder (like U-Net, but lighter)
        self.enc1 = ConvBNReLU(3, 64)
        self.enc2 = ConvBNReLU(64, 128)
        self.enc3 = ConvBNReLU(128, 256)
        self.enc4 = ConvBNReLU(256, 512)
        self.pool = nn.MaxPool2d(2, 2)

        # Decoder
        self.up3 = UpConv(512, 256)
        self.up2 = UpConv(256, 128)
        self.up1 = UpConv(128, 64)

        self.pred = nn.Conv2d(64, 1, kernel_size=1)  # coarse saliency map

        # Residual refinement
        self.refine1 = ConvBNReLU(1, 64)
        self.refine2 = ConvBNReLU(64, 64)
        self.refine_out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Decoder
        d3 = self.up3(e4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        coarse = torch.sigmoid(self.pred(d1))  # Scoarse

        # Residual refinement module
        r = self.refine1(coarse)
        r = self.refine2(r)
        residual = torch.sigmoid(self.refine_out(r))  # Sresidual

        refined = torch.sigmoid(coarse + residual)  # Srefined = Scoarse + Sresidual
        return refined
