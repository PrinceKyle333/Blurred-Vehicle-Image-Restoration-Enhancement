# One container: Express gateway + built React frontend (Node) and the PyTorch FastAPI backend (Python).
# server.ts starts the backend from backend/.venv on 127.0.0.1:8000, so only the Node port is exposed.

# ---- 1. Build the frontend ----
FROM node:24-bookworm-slim AS web
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html vite.config.ts tsconfig.json ./
COPY src ./src
COPY public ./public
RUN npm run build

# ---- 2. Runtime ----
FROM node:24-bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# Python deps (CPU-only PyTorch keeps the image ~1 GB smaller than the CUDA build)
COPY backend/requirements.txt backend/requirements.txt
RUN python3 -m venv backend/.venv \
 && backend/.venv/bin/pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && backend/.venv/bin/pip install --no-cache-dir -r backend/requirements.txt

# Model weights are not in git: download them from the GitHub release "models-v1".
ARG MODELS_URL=https://github.com/PrinceKyle333/Blurred-Vehicle-Image-Restoration-Enhancement/releases/download/models-v1
RUN mkdir -p backend/checkpoints \
 && for f in deblurgan_v2.pth pix2pix_vehicle.pth i2sb_unet_vehicle.pth ddpm_vehicle.pth; do \
      curl -fL --retry 3 -o "backend/checkpoints/$f" "$MODELS_URL/$f" || exit 1; \
    done \
 && ls -l backend/checkpoints

# Node runtime deps and app code
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY server.ts ./
COPY src/server ./src/server
COPY src/types ./src/types
COPY backend ./backend
COPY --from=web /app/dist ./dist

ENV NODE_ENV=production PORT=10000
EXPOSE 10000
CMD ["node", "server.ts"]
