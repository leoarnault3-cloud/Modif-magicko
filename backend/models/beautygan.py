"""
Minimal BeautyGAN wrapper for integration into the prototype backend.

This file provides a lightweight wrapper class `BeautyGANModel` that:
- defines a compatible API: __init__(device), load_state_dict(state_dict), eval(), remove_makeup(tensor)
- expects the checkpoint to contain model weights matching the internal architecture.

Notes:
- BeautyGAN original implementation typically uses generators/discriminators with specific architecture.
  For this prototype we include a simple U-Net-like generator architecture compatible with many checkpoints
  only if they match. If your checkpoint uses a different architecture, replace this file with the proper model code.
- If you don't have a matching checkpoint, the wrapper will not work and the backend will fallback to heuristic removal.
"""

import torch
import torch.nn as nn

# Simple U-Net-ish generator as a reasonable default architecture for makeup removal.
# This is not the canonical BeautyGAN architecture but often checkpoints are custom.
# For production, replace with the exact architecture of the checkpoint you use.
class UNetGenerator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, ngf=64):
        super().__init__()
        # encoder
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, ngf, 4, 2, 1), nn.LeakyReLU(0.2, True))
        self.enc2 = nn.Sequential(nn.Conv2d(ngf, ngf*2, 4, 2, 1), nn.BatchNorm2d(ngf*2), nn.LeakyReLU(0.2, True))
        self.enc3 = nn.Sequential(nn.Conv2d(ngf*2, ngf*4, 4, 2, 1), nn.BatchNorm2d(ngf*4), nn.LeakyReLU(0.2, True))
        self.enc4 = nn.Sequential(nn.Conv2d(ngf*4, ngf*8, 4, 2, 1), nn.BatchNorm2d(ngf*8), nn.LeakyReLU(0.2, True))
        # decoder
        self.dec4 = nn.Sequential(nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1), nn.BatchNorm2d(ngf*4), nn.ReLU(True))
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(ngf*8, ngf*2, 4, 2, 1), nn.BatchNorm2d(ngf*2), nn.ReLU(True))
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(ngf*4, ngf, 4, 2, 1), nn.BatchNorm2d(ngf), nn.ReLU(True))
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(ngf*2, out_ch, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d4 = self.dec4(e4)
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return d1

class BeautyGANModel(nn.Module):
    def __init__(self, device=torch.device("cpu")):
        super().__init__()
        self.device = device
        # instantiate generator
        self.netG = UNetGenerator()
        self.to(device)
        self._is_eval = False

    def forward(self, x):
        return self.netG(x)

    def load_state_dict(self, state_dict):
        """
        Accepts a state_dict (or checkpoint containing 'state_dict') and loads parameters.
        Many checkpoints are saved with different keys; this function attempts to be tolerant.
        """
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            sd = state_dict["state_dict"]
        else:
            sd = state_dict

        # try direct load
        try:
            self.netG.load_state_dict(sd)
            return
        except Exception:
            # try to strip prefixes like "module." or "netG."
            new_sd = {}
            for k, v in sd.items():
                nk = k
                if k.startswith("module."):
                    nk = k[len("module."):]
                if nk.startswith("netG.") or nk.startswith("generator.") or nk.startswith("g."):
                    # try removing the prefix
                    if nk.startswith("netG."):
                        nk = nk[len("netG."):]
                    elif nk.startswith("generator."):
                        nk = nk[len("generator."):]
                    elif nk.startswith("g."):
                        nk = nk[len("g."):]
                new_sd[nk] = v
            self.netG.load_state_dict(new_sd, strict=False)

    def eval(self):
        self._is_eval = True
        self.netG.eval()

    @torch.no_grad()
    def remove_makeup(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        input_tensor: torch.Tensor shape (B,3,H,W), values in [0,1]
        returns tensor same shape, values in [0,1]
        """
        self.netG.to(self.device)
        x = input_tensor.to(self.device)
        out = self.netG(x)
        # output of UNet uses Tanh in our architecture, map to [0,1]
        out = (out + 1.0) / 2.0
        out = torch.clamp(out, 0.0, 1.0)
        return out