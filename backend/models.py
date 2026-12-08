from __future__ import annotations

import base64
import gc
import io
import os
import time
from dataclasses import dataclass
from pathlib import Path
from collections import OrderedDict
from typing import Dict, Optional, Tuple

from PIL import Image

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    architecture: str
    default_checkpoint: str
    env_var: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "gan": ModelSpec(
        model_id="gan",
        name="DeblurGAN-v2 (GAN)",
        architecture="FPN + MobileNetV2 generator (RaGAN-LS)",
        default_checkpoint="checkpoints/deblurgan_v2.pth",
        env_var="DEBLURGAN_CHECKPOINT_PATH",
    ),
    "ddpm": ModelSpec(
        model_id="ddpm",
        name="DDPM (Conditional Diffusion)",
        architecture="Conditional DDPM + U-Net (v-prediction, DDIM sampling)",
        default_checkpoint="checkpoints/ddpm_vehicle.pth",
        env_var="DDPM_CHECKPOINT_PATH",
    ),
    "transformer": ModelSpec(
        model_id="transformer",
        name="Reformer (Transformer)",
        architecture="Reformer (LSH attention, reversible layers)",
        default_checkpoint="checkpoints/reformer_vehicle.pth",
        env_var="REFORMER_CHECKPOINT_PATH",
    ),
}


class CheckpointRegistry:
    """
    Loads trained PyTorch model checkpoints for DeblurGAN-v2, DDPM and Reformer.
    Never simulates output or applies image filters when checkpoints are missing.

    Environment settings for small hosts:
      ENABLED_MODELS     comma-separated model ids to serve (default: all)
      MAX_LOADED_MODELS  0 (default) loads every model at startup; N > 0 loads models on first
                         use and keeps at most N in memory, unloading the least recently used.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent
        self.device = self._resolve_device()
        self.loaded_models: "OrderedDict[str, object]" = OrderedDict()
        self.load_errors: Dict[str, str] = {}
        enabled = os.getenv("ENABLED_MODELS", "").strip()
        self.enabled = {m.strip() for m in enabled.split(",") if m.strip()} if enabled else set(MODEL_SPECS)
        self.max_loaded = max(0, int(os.getenv("MAX_LOADED_MODELS", "0") or 0))
        self.lazy_ready: set = set()  # lazy mode: checkpoint present, loads on first use
        self._load_available_checkpoints()

    def _resolve_device(self) -> str:
        if torch is None:
            return "unavailable"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def resolve_checkpoint_path(self, model_id: str) -> Path:
        spec = MODEL_SPECS[model_id]
        override = os.getenv(spec.env_var)
        if override:
            return Path(override)
        return self.base_dir / spec.default_checkpoint

    def _load_available_checkpoints(self) -> None:
        if torch is None:
            for model_id in MODEL_SPECS:
                self.load_errors[model_id] = "PyTorch is not installed in the Python environment."
            return

        for model_id in MODEL_SPECS:
            ckpt_path = self.resolve_checkpoint_path(model_id)
            if model_id not in self.enabled:
                self.load_errors[model_id] = "Disabled on this deployment (ENABLED_MODELS)."
            elif not ckpt_path.exists():
                self.load_errors[model_id] = f"Checkpoint file not found at {ckpt_path}."
            elif self.max_loaded:
                self.lazy_ready.add(model_id)
            else:
                self._try_load(model_id)

    def _try_load(self, model_id: str) -> bool:
        ckpt_path = self.resolve_checkpoint_path(model_id)
        try:
            self.loaded_models[model_id] = self._load_model(model_id, ckpt_path)
            self.load_errors.pop(model_id, None)
            return True
        except Exception as exc:  # pragma: no cover - hardware/checkpoint dependent
            self.load_errors[model_id] = f"Failed to load checkpoint {ckpt_path.name}: {exc}"
            self.lazy_ready.discard(model_id)
            return False

    def _load_model(self, model_id: str, ckpt_path: Path):
        # Each model has its own module with the architecture and a loader for its state_dict checkpoint.
        if model_id == "gan":
            from deblurgan_vehicle import load_generator as load
        elif model_id == "ddpm":
            from ddpm_vehicle import load_ddpm as load
        else:
            from reformer_vehicle import load_model as load
        model = load(str(ckpt_path), device=self.device)
        if self.device == "cuda":
            self._warm_up(model_id, model)
        return model

    def _warm_up(self, model_id: str, model) -> None:
        # The first CUDA call of each model pays for kernel loading (a few seconds); do it at
        # load time so the first user request runs at full speed.
        image = Image.new("RGB", (96, 64), (128, 128, 128))
        if model_id == "gan":
            from deblurgan_vehicle import deblur_pil

            deblur_pil(model, image)
        elif model_id == "ddpm":
            from ddpm_vehicle import deblur_pil

            deblur_pil(model, image, steps=2, seed=0)
        else:
            from reformer_vehicle import deblur_pil

            deblur_pil(model, image)
        torch.cuda.synchronize()

    def is_available(self, model_id: str) -> bool:
        return model_id in self.loaded_models or model_id in self.lazy_ready

    def _ensure_loaded(self, model_id: str):
        if model_id in self.loaded_models:
            self.loaded_models.move_to_end(model_id)
            return self.loaded_models[model_id]
        if model_id not in self.lazy_ready:
            raise RuntimeError(self.load_errors.get(model_id, "Model checkpoint is not loaded."))
        while len(self.loaded_models) >= self.max_loaded:
            self.loaded_models.popitem(last=False)  # unload least recently used
        gc.collect()
        if not self._try_load(model_id):
            raise RuntimeError(self.load_errors[model_id])
        return self.loaded_models[model_id]

    def get_status(self) -> Dict[str, dict]:
        status: Dict[str, dict] = {}
        for model_id, spec in MODEL_SPECS.items():
            ckpt_path = self.resolve_checkpoint_path(model_id)
            is_loaded = model_id in self.loaded_models
            available = self.is_available(model_id)
            if is_loaded:
                reason = f"Checkpoint loaded on {self.device}."
            elif available:
                reason = f"Checkpoint ready; loads on {self.device} on first use."
            else:
                reason = self.load_errors.get(model_id, "Checkpoint not loaded.")
            status[model_id] = {
                "id": model_id,
                "name": spec.name,
                "available": available,
                "checkpointLoaded": is_loaded,
                "checkpointPath": str(ckpt_path),
                "device": self.device if available else None,
                "reason": reason,
            }
        return status

    @staticmethod
    def _encode_image(image: Image.Image) -> Tuple[str, str]:
        # JPEG by default: a 12 MP PNG is ~20-30 MB (slow to encode and to send), while the models
        # work at 256-384 px, so lossless output adds no detail. RESULT_FORMAT=png restores PNG.
        buf = io.BytesIO()
        if os.getenv("RESULT_FORMAT", "jpeg").strip().lower() == "png":
            image.save(buf, format="PNG")
            mime = "image/png"
        else:
            image.convert("RGB").save(buf, format="JPEG", quality=int(os.getenv("RESULT_JPEG_QUALITY", "92")))
            mime = "image/jpeg"
        return base64.b64encode(buf.getvalue()).decode("ascii"), mime

    def run_inference(self, model_id: str, image: Image.Image) -> dict:
        if model_id not in MODEL_SPECS:
            raise KeyError(f"Unknown model id: {model_id}")
        if torch is None:
            raise RuntimeError(self.load_errors.get(model_id, "PyTorch is not installed."))

        spec = MODEL_SPECS[model_id]
        model = self._ensure_loaded(model_id)

        if model_id == "gan":
            return self._run_gan(spec, model, image)
        if model_id == "ddpm":
            return self._run_ddpm(spec, model, image)
        return self._run_reformer(spec, model, image)

    def _run_gan(self, spec: ModelSpec, model, image: Image.Image) -> dict:
        # deblur_pil resizes to the training resolution (384px longest side),
        # restores in one pass and resizes back to the original size.
        from deblurgan_vehicle import deblur_pil

        return self._timed_pil_result(spec, lambda: deblur_pil(model, image))

    def _run_ddpm(self, spec: ModelSpec, model, image: Image.Image) -> dict:
        # deblur_pil scales the shorter side to the training size (256px), samples
        # with DDIM and resizes back to the original size.
        from ddpm_vehicle import deblur_pil

        steps = int(os.getenv("DDPM_STEPS", "50"))
        seed_env = os.getenv("DDPM_SEED", "42")
        seed = int(seed_env) if seed_env.strip() else None
        return self._timed_pil_result(spec, lambda: deblur_pil(model, image, steps=steps, seed=seed))

    def _run_reformer(self, spec: ModelSpec, model, image: Image.Image) -> dict:
        # deblur_pil resizes to the training resolution (384px longest side), pads to a square,
        # restores in one pass with a fixed LSH seed, then enlarges only the predicted correction
        # and adds it to the full-resolution photo (native_residual).
        from reformer_vehicle import deblur_pil

        return self._timed_pil_result(spec, lambda: deblur_pil(model, image))

    def _timed_pil_result(self, spec: ModelSpec, run) -> dict:
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        restored = run()
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        encoded, mime = self._encode_image(restored)
        return {
            "modelId": spec.model_id,
            "modelName": spec.name,
            "architecture": spec.architecture,
            "imageBase64": encoded,
            "mimeType": mime,
            "inferenceTimeMs": round(elapsed_ms, 2),
            "width": restored.size[0],
            "height": restored.size[1],
        }
