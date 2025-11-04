Instructions for ONNX export and quantization of BeautyGAN model (CPU optimization)

Overview
- export_to_onnx.py: exports the BeautyGAN generator (backend/models/beautygan.py) with a given checkpoint to an ONNX file.
- quantize_onnx.py: performs post-training quantization on the exported ONNX model using onnxruntime-tools (dynamic quantization / QDQ + integer quantization).
- These steps can reduce CPU inference time and memory usage. Results depend on model architecture and checkpoint.

Prerequisites (local environment)
- Python 3.8+
- A virtualenv with the backend requirements plus:
  pip install onnx onnxruntime onnxruntime-tools

Files locations
- Place your checkpoint at backend/models/beautygan.pth
- Run scripts from repository root: python3 scripts/export_to_onnx.py --checkpoint backend/models/beautygan.pth --output backend/models/beautygan.onnx
- Then quantize: python3 scripts/quantize_onnx.py --input backend/models/beautygan.onnx --output backend/models/beautygan.quant.onnx

Notes
- The wrapper in backend/models/beautygan.py must match the checkpoint (state_dict keys). If not, adapt the wrapper or use the original model implementation.
- Always test the quantized model for quality degradation.