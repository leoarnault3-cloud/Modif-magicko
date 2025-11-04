#!/usr/bin/env python3
"""
Export BeautyGAN generator to ONNX.

Usage:
  python scripts/export_to_onnx.py --checkpoint backend/models/beautygan.pth --output backend/models/beautygan.onnx --img-size 256

Requirements:
  python -m pip install torch torchvision onnx
"""
import argparse
import torch
import sys
import os

# ensure repo backend is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from models.beautygan import BeautyGANModel  # type: ignore
from PIL import Image
import torchvision.transforms as T

def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    return ck

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to beautygan.pth")
    p.add_argument("--output", required=True, help="ONNX output path")
    p.add_argument("--img-size", type=int, default=256, help="Square image size used for export (256 or 512 recommended)")
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        print("Checkpoint not found:", args.checkpoint)
        return

    device = torch.device("cpu")
    model = BeautyGANModel(device=device)
    ck = load_checkpoint(args.checkpoint)
    try:
        model.load_state_dict(ck)
    except Exception as e:
        print("Warning: load_state_dict raised:", e)
        # try passing raw ck (fallback)
        try:
            model.load_state_dict(ck)
        except Exception as e2:
            print("Failed to load checkpoint. You may need to adapt models/beautygan.py to match the checkpoint architecture.")
            raise

    model.eval()

    # dummy input
    import numpy as np
    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32, device=device)

    onnx_path = args.output
    print("Exporting ONNX to", onnx_path)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "h", 3: "w"}, "output": {0: "batch", 2: "h", 3: "w"}}
    )
    print("ONNX export completed.")

if __name__ == "__main__":
    main()