# Python & PyTorch Inference Backend

This directory contains the FastAPI + PyTorch REST service consumed by the Express gateway (`/api/models/status` and `/api/restore`).

## Expected Trained Checkpoints

Place your trained model files in `backend/checkpoints/` (or override paths via environment variables):

- `backend/checkpoints/deblurgan_v2.pth` (`DEBLURGAN_CHECKPOINT_PATH`), loaded with `backend/deblurgan_vehicle.py` (FPN + MobileNetV2 generator; training settings in `deblurgan_config.json`)
- `backend/checkpoints/ddpm_vehicle.pth` (`DDPM_CHECKPOINT_PATH`), loaded with `backend/ddpm_vehicle.py` (settings in `ddpm_config.json` next to it). Optional: `DDPM_STEPS` (DDIM steps, default 50, about 90 s per image on CPU) and `DDPM_SEED` (default 42; empty for random)
- `backend/checkpoints/restormer_deblur_final.pth` (`RESTORMER_CHECKPOINT_PATH`), loaded with `backend/restormer_vehicle.py` (Restormer, dim 48, blocks 4/6/6/8; architecture settings stored in the checkpoint). Optional: `RESTORMER_MAX_SIDE` (longest side processed, default 512, about 20 s per image on CPU; `0` = full resolution), `RESTORMER_TILE` (default 512) and `RESTORMER_TILE_OVERLAP` (default 32)

For machines with little memory:

- `ENABLED_MODELS`: comma-separated model ids to serve (`gan,ddpm,transformer`); default is all. Disabled models are reported as unavailable.
- `MAX_LOADED_MODELS`: `0` (default) loads every model at startup. `N > 0` loads models on first use and keeps at most `N` in memory, unloading the least recently used.

"Compare All" runs every model that is available and skips the rest.

## Running Locally

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then configure `PYTORCH_API_URL=http://127.0.0.1:8000` in the root environment before starting the web server (`npm run dev`).
