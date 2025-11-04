#!/usr/bin/env python3
"""
FastAPI backend - CPU mode with BeautyGAN (makeup removal) + GFPGAN (face enhancement).

This version auto-detects and uses a quantized ONNX BeautyGAN model (backend/models/beautygan.quant.onnx)
via onnxruntime when present (fastest on CPU). If no ONNX quant model is found, it falls back to:
 - torch BeautyGAN (backend/models/beautygan.pth) if available, otherwise
 - a simple heuristic remover.

The API allows the client to request a particular inference backend via the `mode` parameter:
 - mode="auto" (default): prefer ONNX quant if present, else torch if present, else fallback heuristic
 - mode="onnx": force using ONNX quant model; returns error if missing
 - mode="torch": force using torch BeautyGAN; returns error if missing
 - mode="fast": use heuristic fallback

Notes:
 - ONNX runtime is optional. If you want to use ONNX quant model, install onnxruntime:
     pip install onnxruntime
 - For best CPU perf, export & quantize the model to backend/models/beautygan.quant.onnx (see scripts/)
 - Running heavy models on CPU will be slow; ONNX quant helps a lot.
"""
import os
import io
import uuid
import time
import shutil
import threading
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, ImageFilter
import numpy as np

# ML libs
import torch
import torchvision.transforms as T

# Optional ONNX runtime
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except Exception:
    ONNXRUNTIME_AVAILABLE = False

# Try import GFPGAN (may require extra weights)
try:
    from gfpgan import GFPGANer
    GFPGAN_AVAILABLE = True
except Exception:
    GFPGAN_AVAILABLE = False

# Local beautygan implementation (torch)
try:
    from models.beautygan import BeautyGANModel  # type: ignore
    BEAUTYGAN_AVAILABLE = True
except Exception:
    BEAUTYGAN_AVAILABLE = False

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
STORAGE_DIR = os.path.join(BASE_DIR, "..", "storage")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

CLEANUP_INTERVAL = 60
MAX_AGE_SECONDS = 10 * 60  # 10 minutes

app = FastAPI(title="Remove Makeup Prototype (BeautyGAN: ONNX auto-detect + torch fallback)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def cleanup_worker():
    while True:
        now = time.time()
        for fname in os.listdir(STORAGE_DIR):
            path = os.path.join(STORAGE_DIR, fname)
            try:
                mtime = os.path.getmtime(path)
                if now - mtime > MAX_AGE_SECONDS:
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.remove(path)
            except FileNotFoundError:
                pass
        time.sleep(CLEANUP_INTERVAL)

threading.Thread(target=cleanup_worker, daemon=True).start()

# -----------------------
# Model loading: ONNX quant (onnxruntime) and BeautyGAN (torch)
# -----------------------
device = torch.device("cpu")

# ONNX session (lazy init if file present)
onnx_session = None
onnx_path = os.path.join(MODELS_DIR, "beautygan.quant.onnx")
if ONNXRUNTIME_AVAILABLE and os.path.exists(onnx_path):
    try:
        providers = ["CPUExecutionProvider"]
        onnx_session = ort.InferenceSession(onnx_path, providers=providers)
        print("ONNX Runtime session loaded for", onnx_path)
    except Exception as e:
        print("Failed to create ONNX Runtime session:", e)
        onnx_session = None
else:
    if not ONNXRUNTIME_AVAILABLE:
        print("onnxruntime not installed; ONNX path will be ignored until onnxruntime is available.")
    else:
        print("ONNX quant model not found at", onnx_path)

# Torch BeautyGAN (fallback)
beautygan = None
if BEAUTYGAN_AVAILABLE:
    try:
        beautygan = BeautyGANModel(device=device)
        beautygan_weights = os.path.join(MODELS_DIR, "beautygan.pth")
        if os.path.exists(beautygan_weights):
            ckpt = torch.load(beautygan_weights, map_location=device)
            try:
                beautygan.load_state_dict(ckpt)
            except Exception:
                # attempt tolerant load inside wrapper
                beautygan.load_state_dict(ckpt)
            beautygan.eval()
            print("Torch BeautyGAN loaded from", beautygan_weights)
        else:
            print("Torch BeautyGAN weights not found at", beautygan_weights, "; torch model will be unavailable until weights are provided.")
            beautygan = None
    except Exception as e:
        print("Failed to initialize BeautyGAN (torch):", e)
        beautygan = None
else:
    print("BeautyGAN torch wrapper (models/beautygan.py) not available; create it to use torch fallback.")

# GFPGAN (optional enhancement)
gfpganer = None
if GFPGAN_AVAILABLE:
    try:
        gfpganer = GFPGANer(model_path=None, upscale=1, arch='clean', channel_multiplier=2)
        print("GFPGAN available.")
    except Exception as e:
        print("GFPGAN import failed or weights missing:", e)
        gfpganer = None

# -----------------------
# Utilities & transforms
# -----------------------
to_tensor = T.ToTensor()
to_pil = T.ToPILImage()

def pil_to_tensor(img: Image.Image, target_size: Optional[int] = 256) -> torch.Tensor:
    # Resize moderately for faster inference if large; model expects square but wrapper uses dynamic axes
    if target_size is not None:
        img = img.resize((target_size, target_size), resample=Image.BICUBIC)
    return to_tensor(img).unsqueeze(0).to(device)

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    t = t.squeeze(0).clamp(0,1).cpu()
    return to_pil(t)

def pil_to_numpy_nhwc(img: Image.Image, target_size: Optional[int] = 256) -> np.ndarray:
    # return float32 NHWC in range [0,1]
    if target_size is not None:
        img = img.resize((target_size, target_size), resample=Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    # model expects NCHW; ONNX session input is typically NCHW; we'll transpose when running
    return arr

# -----------------------
# Inference backends
# -----------------------
def run_onnx_removal(img: Image.Image, input_name: str = "input", target_size: int = 256) -> Optional[Image.Image]:
    """
    Run ONNX quant model via onnxruntime. Expects a single input named 'input' with shape (N,3,H,W) float32.
    Returns PIL Image if success, else None.
    """
    if onnx_session is None:
        return None
    try:
        # prepare input: NCHW float32
        img_np = pil_to_numpy_nhwc(img, target_size=target_size)  # NHWC
        img_nchw = np.transpose(img_np, (2,0,1))[None, :, :, :].astype(np.float32)  # NCHW
        # run
        outputs = onnx_session.run(None, {onnx_session.get_inputs()[0].name: img_nchw})
        out = outputs[0]  # assume single output NCHW
        # clamp and convert to HWC uint8
        out = np.clip(out, 0.0, 1.0)
        out_hwc = np.transpose(out[0], (1,2,0))
        out_img = (out_hwc * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_img)
    except Exception as e:
        print("ONNX runtime failure:", e)
        return None

def run_beautygan_removal(img: Image.Image, target_size: int = 256) -> Optional[Image.Image]:
    if beautygan is None:
        return None
    try:
        inp = pil_to_tensor(img, target_size=target_size)
        with torch.no_grad():
            out = beautygan.remove_makeup(inp)  # expects tensor in [0,1]
        return tensor_to_pil(out)
    except Exception as e:
        print("BeautyGAN (torch) failure:", e)
        return None

def run_gfpgan_enhance(img: Image.Image) -> Image.Image:
    if gfpganer is None:
        return img
    try:
        img_np = np.asarray(img)[:, :, ::-1]  # RGB->BGR
        cropped_faces, restored_faces, restored_img = gfpganer.enhance(img_np, has_aligned=False, only_center_face=False, paste_back=True)
        restored_rgb = restored_img[:, :, ::-1]
        return Image.fromarray(restored_rgb)
    except Exception as e:
        print("GFPGAN enhancement failed:", e)
        return img

# Simple heuristic fallback if no model available
def simple_makeup_removal(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
    arr = np.array(img).astype(np.float32) / 255.0
    gray = np.expand_dims(np.mean(arr, axis=2), axis=2)
    out = arr * 0.7 + gray * 0.3
    out = np.clip(out, 0, 1)
    out = (out * 255).astype(np.uint8)
    return Image.fromarray(out)

# -----------------------
# API endpoints
# -----------------------
@app.post("/api/remove-makeup")
async def remove_makeup(file: UploadFile = File(...), mode: str = "auto", target_size: int = 256):
    """
    mode:
      - "auto" (default): prefer ONNX quant if present, else torch BeautyGAN if present, else fallback heuristic.
      - "onnx": force using ONNX quant model (error if missing)
      - "torch": force using torch BeautyGAN (error if missing)
      - "fast": use heuristic fallback
    target_size: resizes the face to this square size before running the model (256 recommended for CPU)
    """
    mode = (mode or "auto").lower()
    if mode not in ("auto", "onnx", "torch", "fast"):
        raise HTTPException(status_code=400, detail="Invalid mode parameter")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    job_id = str(uuid.uuid4())
    job_dir = os.path.join(STORAGE_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    input_path = os.path.join(job_dir, "input.jpg")
    output_path = os.path.join(job_dir, "output.jpg")
    with open(input_path, "wb") as f:
        f.write(contents)

    processed = None
    start_t = time.time()

    # mode decision logic
    tried = []
    if mode == "auto":
        # prefer ONNX quant if available
        if onnx_session is not None:
            processed = run_onnx_removal(img, target_size=target_size)
            tried.append("onnx")
        if processed is None and beautygan is not None:
            processed = run_beautygan_removal(img, target_size=target_size)
            tried.append("torch")
        if processed is None:
            processed = simple_makeup_removal(img)
            tried.append("heuristic")
    elif mode == "onnx":
        if onnx_session is None:
            raise HTTPException(status_code=404, detail="ONNX quant model not available or onnxruntime not installed")
        processed = run_onnx_removal(img, target_size=target_size)
        tried.append("onnx")
        if processed is None:
            raise HTTPException(status_code=500, detail="ONNX runtime failed during inference")
    elif mode == "torch":
        if beautygan is None:
            raise HTTPException(status_code=404, detail="Torch BeautyGAN model or weights not available")
        processed = run_beautygan_removal(img, target_size=target_size)
        tried.append("torch")
        if processed is None:
            raise HTTPException(status_code=500, detail="Torch BeautyGAN failed during inference")
    elif mode == "fast":
        processed = simple_makeup_removal(img)
        tried.append("heuristic")

    # Optional enhancement
    processed = run_gfpgan_enhance(processed)

    processed.save(output_path, format="JPEG", quality=92)
    elapsed = time.time() - start_t

    return JSONResponse({
        "job_id": job_id,
        "download_url": f"/api/result/{job_id}",
        "processing_seconds": elapsed,
        "mode_requested": mode,
        "tried_backends": tried
    })

@app.get("/api/result/{job_id}")
def get_result(job_id: str):
    job_dir = os.path.join(STORAGE_DIR, job_id)
    output_path = os.path.join(job_dir, "output.jpg")
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Result not found or expired")
    return FileResponse(output_path, media_type="image/jpeg", filename="result.jpg")

@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    job_dir = os.path.join(STORAGE_DIR, job_id)
    input_path = os.path.join(job_dir, "input.jpg")
    output_path = os.path.join(job_dir, "output.jpg")
    status = {
        "exists": os.path.exists(job_dir),
        "has_input": os.path.exists(input_path),
        "has_output": os.path.exists(output_path)
    }
    return JSONResponse(status)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)