"""U-Net baseline (four down-sampling stages, 64 base channels; about 31 million parameters)."""
import torch
import torch.nn as nn


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=64):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1]),
                                  DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])])
        self.pool = nn.MaxPool2d(2, 2)
        self.bottleneck = DoubleConv(c[3], c[4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in (3, 2, 1, 0)])
        self.dec = nn.ModuleList([DoubleConv(2 * c[i], c[i]) for i in (3, 2, 1, 0)])
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        x = x / 255.0                                   # images arrive as 0-255
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)                             # skip connection taken before pooling
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([skip, up(x)], dim=1))
        return self.head(x)                             # logits: sigmoid >= 0.5 is the same as logit >= 0
