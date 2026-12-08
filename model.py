"""2D / 2.5D U-Net that inpaints a vertical band (the gap) in a seismic section.

Input  (B, 2K+2, T, W): 2K+1 neighbouring masked sections scaled to [0, 1]
                        (gap set to 0; the centre one is the section to fill)
                        followed by the gap mask. K=0 is the plain 2D model.
Output (B, 1, T, W): reconstructed centre section in [0, 1]; only the gap is used.
"""
import torch
import torch.nn as nn


def block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, base: int = 32, depth: int = 4, neigh: int = 0):
        super().__init__()
        self.center = neigh
        chans = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c_prev = 2 * neigh + 2
        for c in chans[:-1]:
            self.down.append(block(c_prev, c))
            c_prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottom = block(chans[-2], chans[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c in reversed(chans[:-1]):
            self.up.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
            self.dec.append(block(c * 2, c))
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        masked, mask = x[:, self.center:self.center + 1], x[:, -1:]
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        pred = torch.sigmoid(self.out(x))
        # keep the known samples exactly, predict only inside the gap
        return masked * (1 - mask) + pred * mask


def load_model(path: str, device: str = "cuda") -> UNet:
    """Load weights saved by train.py (new format with config, or the first plain 2D run)."""
    ckpt = torch.load(path, map_location=device)
    if "config" in ckpt:
        cfg = ckpt["config"]
        model = UNet(base=cfg["base"], neigh=cfg["neigh"])
        model.load_state_dict(ckpt["state"])
    else:
        model = UNet()
        model.load_state_dict(ckpt)
    return model.to(device).eval()
