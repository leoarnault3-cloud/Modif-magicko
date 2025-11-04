```markdown
# Models for Remove Makeup Prototype (BeautyGAN)

This folder should contain the pretrained model weights used by the backend.

Recommended files:
- beautygan.pth  -> pretrained weights for BeautyGAN (place in backend/models/)
- GFPGAN weights are typically managed by the gfpgan package; if needed, follow GFPGAN repo instructions.

Notes:
- The included `beautygan.py` provides a U-Net-like generator wrapper for easy integration in the prototype.
  Many official BeautyGAN implementations use different architectures; to use an exact checkpoint, replace
  `beautygan.py` with the implementation matching your checkpoint or export the generator to a compatible state_dict.
- If you do not have a matching BeautyGAN checkpoint, the backend will fallback to a heuristic removal (lower quality).

Downloading weights:
- Run: `cd backend/models && ./download_models.sh`
- If the download URL is a placeholder or fails, obtain a checkpoint from the BeautyGAN repository you're using and place it as `beautygan.pth`.

Licences:
- Respect each model's licence. Do not use commercial weights / checkpoints without complying with their terms.