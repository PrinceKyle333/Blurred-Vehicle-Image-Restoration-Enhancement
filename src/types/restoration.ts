export const MODEL_IDS = ['gan', 'pix2pix', 'diffusion', 'ddpm', 'transformer'] as const;
export type ModelId = (typeof MODEL_IDS)[number];
export type ModelSelection = ModelId | 'all';

export function isModelId(value: unknown): value is ModelId {
  return typeof value === 'string' && (MODEL_IDS as readonly string[]).includes(value);
}

export interface ModelDefinition {
  id: ModelId;
  name: string;
  shortLabel: string;
  architecture: string;
  summary: string;
  checkpointFile: string;
}

export interface ModelAvailability {
  id: ModelId;
  name: string;
  available: boolean;
  checkpointLoaded: boolean;
  checkpointPath: string;
  device: string | null;
  reason: string;
}

export interface ModelsStatusResponse {
  backendConnected: boolean;
  backendUrlConfigured: boolean;
  checkedAt: string;
  message: string;
  models: Record<ModelId, ModelAvailability>;
}

export interface RestoredModelResult {
  modelId: ModelId;
  modelName: string;
  architecture: string;
  imageDataUrl: string;
  mimeType: string;
  inferenceTimeMs: number;
  width: number;
  height: number;
}

export interface RestoreSuccessResponse {
  status: 'ok';
  selectedModel: ModelSelection;
  totalElapsedMs: number;
  results: RestoredModelResult[];
}

export interface RestoreUnavailableError {
  status: 'unavailable' | 'error';
  code: 'MODEL_UNAVAILABLE' | 'INVALID_INPUT' | 'BACKEND_ERROR';
  message: string;
  details?: string;
  unavailableModels?: ModelId[];
}

export interface UploadedImageInfo {
  file: File;
  previewUrl: string;
  name: string;
  sizeBytes: number;
  mimeType: string;
  width: number | null;
  height: number | null;
  isSample: boolean;
}

export interface RestorationHistoryEntry {
  id: string;
  createdAt: string;
  originalFilename: string;
  originalMimeType: string;
  originalSizeBytes: number;
  originalWidth: number | null;
  originalHeight: number | null;
  originalImageDataUrl: string;
  selectedModel: ModelSelection;
  totalElapsedMs: number;
  results: RestoredModelResult[];
}

export const MODEL_DEFINITIONS: ModelDefinition[] = [
  {
    id: 'gan',
    name: 'DeblurGAN-v2',
    shortLabel: 'GAN',
    architecture: 'FPN + MobileNetV2 generator (RaGAN-LS)',
    summary: 'Single-pass adversarial generator tuned for sharp edges and rapid inference.',
    checkpointFile: 'checkpoints/deblurgan_v2.pth',
  },
  {
    id: 'pix2pix',
    name: 'Pix2Pix',
    shortLabel: 'cGAN',
    architecture: 'U-Net generator + PatchGAN (cGAN + L1)',
    summary: 'Classic conditional GAN: a skip-connected U-Net translates the blurred image to a sharp one in one pass.',
    checkpointFile: 'checkpoints/pix2pix_vehicle.pth',
  },
  {
    id: 'diffusion',
    name: 'I2SB',
    shortLabel: 'Diffusion',
    architecture: 'Image-to-Image Schrodinger Bridge + U-Net denoiser',
    summary: 'Diffusion bridge that walks from the blurred image to a sharp estimate in 10 steps.',
    checkpointFile: 'checkpoints/i2sb_unet_vehicle.pth',
  },
  {
    id: 'ddpm',
    name: 'DDPM',
    shortLabel: 'Conditional Diffusion',
    architecture: 'Conditional DDPM + U-Net (v-prediction, DDIM sampling)',
    summary: 'Denoises pure noise into a sharp image guided by the blurred input, over 50 DDIM steps.',
    checkpointFile: 'checkpoints/ddpm_vehicle.pth',
  },
  {
    id: 'transformer',
    name: 'Restormer',
    shortLabel: 'Transformer',
    architecture: 'Multi-Dconv Head Transposed Attention',
    summary: 'Hierarchical Vision Transformer capturing long-range motion blur across high-res frames.',
    checkpointFile: 'checkpoints/restormer.pth',
  },
];
