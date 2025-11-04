```markdown
# Remove Makeup Prototype — CPU Full (BeautyGAN + GFPGAN)

Tu as choisi l'option CPU-full : BeautyGAN (makeup removal) + GFPGAN (restauration) intégrés en backend.

Important:
- Sans GPU, le traitement sera lent (attends plusieurs minutes par image selon ta CPU).
- Pour de meilleures performances, exécute cette image sur une machine avec GPU NVIDIA + CUDA (instructions plus bas).

Structure:
- backend/ : FastAPI backend (app.py)
- backend/models/ : modèles et script download_models.sh
- frontend/ : interface React (inchangée)
- backend/Dockerfile : backend CPU image

Installation & exécution locale (recommandé pour tests)
1. Télécharger les poids BeautyGAN :
   cd backend/models
   ./download_models.sh
   (Si le script échoue, télécharge manuellement beautygan.pth dans backend/models/)

2. Lancer backend localement sans Docker :
   cd backend
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python app.py
   -> Backend écoute sur http://localhost:8000

3. Lancer le frontend (si déjà présent) :
   cd frontend
   npm install
   npm start
   -> Frontend sur http://localhost:3000

Utilisation via Docker (CPU)
1. Construire l'image:
   docker build -t remove-makeup-backend -f backend/Dockerfile backend
2. Monter les modèles et storage pour persistance temporaire:
   docker run --rm -p 8000:8000 -v $(pwd)/backend/models:/app/models -v $(pwd)/storage:/app/../storage remove-makeup-backend

Endpoints
- POST /api/remove-makeup (form-data: file) -> returns job_id + /api/result/{job_id}
- GET /api/result/{job_id} -> download processed image (expires after 10 minutes)

Switch to GPU later
- Replace base image in Dockerfile with nvidia/cuda image and install torch with CUDA.
- Ensure nvidia-docker2 / container toolkit installed and run container with --gpus all.

Notes & troubleshooting
- If BeautyGAN checkpoint is not available or incompatible with the simple wrapper, the backend will use the heuristic fallback so you can still test the pipeline.
- GFPGAN requires the gfpgan package; it may download its weights automatically on first use.
- Expect long processing times on CPU. For many tests prefer cloud GPU (AWS/GCP/RunPod/Paperspace).