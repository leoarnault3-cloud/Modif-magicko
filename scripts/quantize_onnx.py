#!/usr/bin/env python3
"""
Quantize an ONNX model for faster CPU inference.

Two quantization modes supported:
- dynamic: dynamic quantization (weights -> int8 where applicable)
- static (QDQ) via onnxruntime-tools (requires calibration dataset): not implemented here

Usage:
  pip install onnxruntime onnxruntime-tools onnx
  python scripts/quantize_onnx.py --input backend/models/beautygan.onnx --output backend/models/beautygan.quant.onnx --mode dynamic

This script uses onnxruntime-tools quantization APIs.
"""
import argparse
import os
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input ONNX model")
    p.add_argument("--output", required=True, help="Output quantized ONNX model")
    p.add_argument("--mode", choices=["dynamic","qat"], default="dynamic", help="Quantization mode (dynamic recommended)")
    args = p.parse_args()

    if not os.path.exists(args.input):
        print("Input ONNX model not found:", args.input)
        return

    if args.mode == "dynamic":
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
        except Exception as e:
            print("Please install onnxruntime and onnxruntime-tools: pip install onnxruntime onnxruntime-tools")
            raise
        print("Running dynamic quantization...")
        quantize_dynamic(model_input=args.input, model_output=args.output, weight_type=QuantType.QInt8)
        print("Quantized model saved to", args.output)
    else:
        print("qat mode not implemented in this script; consider using onnxruntime-tools calibration workflows.")
        return

if __name__ == "__main__":
    main()