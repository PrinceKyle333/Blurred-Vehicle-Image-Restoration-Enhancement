# Python & PyTorch Inference Backend

This directory contains the FastAPI + PyTorch REST service consumed by the Express gateway (`/api/models/status` and `/api/restore`).

## Expected Trained Checkpoints

Place your trained model files in `backend/checkpoints/` (or override paths via environment variables):

- `backend/checkpoints/deblurgan_v2.pth` (`DEBLURGAN_CHECKPOINT_PATH`), loaded with `backend/deblurgan_vehicle.py` (FPN + MobileNetV2 generator; training settings in `deblurgan_config.json`)
- `backend/checkpoints/ddpm_vehicle.pth` (`DDPM_CHECKPOINT_PATH`), loaded with `backend/ddpm_vehicle.py` (settings in `ddpm_config.json` next to it). Optional: `DDPM_STEPS` (DDIM steps, default 50, about 90 s per image on CPU) and `DDPM_SEED` (default 42; empty for random)
- `backend/checkpoints/reformer_vehicle.pth` (`REFORMER_CHECKPOINT_PATH`), loaded with `backend/reformer_vehicle.py` (Reformer over 4x4 patch tokens: embed dim 256, depth 6, 8 heads, LSH bucket 64; architecture settings stored in the checkpoint, training settings in `reformer_config.json`). Needs `reformer_pytorch==1.4.4`. Works at 384px longest side and adds the predicted correction, enlarged, to the full-resolution photo (`native_residual`); about 3 s per image on CPU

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
