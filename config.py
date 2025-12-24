"""
VTrackAI Configuration
Central configuration for model paths, GPU settings, and processing constraints.
"""

import torch
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
TEMP_DIR = ROOT_DIR / "temp"
OUTPUT_DIR = ROOT_DIR / "outputs"
ASSETS_DIR = ROOT_DIR / "assets"

# Create directories if they don't exist
TEMP_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Model checkpoint paths
SAM2_CHECKPOINT = CHECKPOINTS_DIR / "sam2_hiera_base_plus.pt"
SAM_AUDIO_CHECKPOINT = CHECKPOINTS_DIR / "sam_audio.pt"
GROUNDING_DINO_CONFIG = CHECKPOINTS_DIR / "GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = CHECKPOINTS_DIR / "groundingdino_swint_ogc.pth"
PROPAINTER_CHECKPOINT = CHECKPOINTS_DIR / "propainter.pth"

# GPU settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_VRAM_GB = 12
ENABLE_HALF_PRECISION = True  # Use FP16 to save memory

# Video constraints
MAX_VIDEO_DURATION = 10  # seconds
MAX_RESOLUTION = (854, 480)  # 480p (width, height)
TARGET_FPS = 30
SUPPORTED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.mkv']
MAX_VIDEO_SIZE_MB = 100

# Audio settings
AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 2  # Stereo
AUDIO_STEMS = ['drums', 'vocals', 'bass', 'other']
SUPPORTED_AUDIO_FORMATS = ['.wav', '.mp3', '.flac']

# Processing settings
BATCH_SIZE = 1  # Process one video at a time
NUM_WORKERS = 4  # For data loading
CACHE_FRAMES = True  # Cache extracted frames

# Grounding DINO settings
GROUNDING_DINO_BOX_THRESHOLD = 0.3
GROUNDING_DINO_TEXT_THRESHOLD = 0.25

# ProPainter settings
PROPAINTER_QUALITY_MODE = "high"  # "fast" or "high"
PROPAINTER_NEIGHBOR_LENGTH = 10  # Temporal window

# UI settings
GRADIO_SERVER_PORT = 7860
GRADIO_SHARE = False  # Set to True for public sharing
GRADIO_THEME = "soft"

# Logging
LOG_LEVEL = "INFO"
ENABLE_PROGRESS_BAR = True

def validate_checkpoints():
    """Check if all required model checkpoints exist."""
    checkpoints = {
        "SAM 2": SAM2_CHECKPOINT,
        "Grounding DINO": GROUNDING_DINO_CHECKPOINT,
        "Grounding DINO Config": GROUNDING_DINO_CONFIG,
    }
    
    missing = []
    for name, path in checkpoints.items():
        if not path.exists():
            missing.append(f"{name}: {path}")
    
    if missing:
        print("⚠️  Missing checkpoints:")
        for m in missing:
            print(f"   - {m}")
        print("\nRun: bash checkpoints/download_ckpts.sh")
        return False
    
    return True

def get_device_info():
    """Get GPU device information."""
    if torch.cuda.is_available():
        return {
            "device": "cuda",
            "name": torch.cuda.get_device_name(0),
            "memory_total": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "memory_allocated": torch.cuda.memory_allocated(0) / 1e9,
        }
    return {"device": "cpu", "name": "CPU", "memory_total": 0, "memory_allocated": 0}
