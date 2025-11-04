```markdown
ONNX export & quantization — quick guide

1) Setup environment
   python3 -m venv .venv-onnx
   source .venv-onnx/bin/activate
   pip install --upgrade pip
   pip install torch torchvision onnx onnxruntime onnxruntime-tools

2) Ensure your checkpoint is present:
   backend/models/beautygan.pth

3) Export to ONNX (example 256x256):
   python scripts/export_to_onnx.py --checkpoint backend/models/beautygan.pth --output backend/models/beautygan.onnx --img-size 256

4) Quantize (dynamic quantization):
   python scripts/quantize_onnx.py --input backend/models/beautygan.onnx --output backend/models/beautygan.quant.onnx --mode dynamic

5) Use quantized model in inference
   - Option A: modify backend to use onnxruntime for inference (recommended for CPU).
   - Option B: if you prefer torch, load the original checkpoint (no ONNX) and keep using torch (slower).

Example minimal usage (Python) with onnxruntime:
```python
import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms
sess = ort.InferenceSession("backend/models/beautygan.quant.onnx", providers=["CPUExecutionProvider"])
transform = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor()])
img = Image.open("input.jpg").convert("RGB")
inp = transform(img).unsqueeze(0).numpy().astype(np.float32)
out = sess.run(None, {"input": inp})[0]  # out shape (1,3,H,W)
# post-process and save
```

Notes
- ONNX export may fail if the wrapper architecture does not match the checkpoint. In that case adapt backend/models/beautygan.py to the original model or use the original codebase for export.
- Quantization can slightly degrade visual quality — validate outputs for acceptable results.
```