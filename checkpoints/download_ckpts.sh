#!/bin/bash

# VTrackAI Model Checkpoint Downloader
# Downloads SAM 2, SAM Audio, Grounding DINO, and ProPainter checkpoints

set -e

echo "🚀 Downloading VTrackAI model checkpoints..."
echo "⚠️  Total download size: ~10GB. This may take a while."
echo ""

# Create checkpoints directory
mkdir -p checkpoints
cd checkpoints

# SAM 2 Base Model (~300MB)
echo "📦 Downloading SAM 2 base model..."
if [ ! -f "sam2_hiera_base_plus.pt" ]; then
    wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt
    echo "✅ SAM 2 downloaded"
else
    echo "⏭️  SAM 2 already exists"
fi

# SAM Audio Model (~2GB)
echo "📦 Downloading SAM Audio model..."
if [ ! -f "sam_audio.pt" ]; then
    # Note: Replace with actual SAM Audio download URL when available
    echo "⚠️  SAM Audio URL placeholder - update with official release"
    # wget https://dl.fbaipublicfiles.com/sam_audio/sam_audio.pt
else
    echo "⏭️  SAM Audio already exists"
fi

# Grounding DINO (~700MB)
echo "📦 Downloading Grounding DINO..."
if [ ! -f "groundingdino_swint_ogc.pth" ]; then
    wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
    echo "✅ Grounding DINO downloaded"
else
    echo "⏭️  Grounding DINO already exists"
fi

# Grounding DINO config
if [ ! -f "GroundingDINO_SwinT_OGC.py" ]; then
    wget https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
fi

# ProPainter (~6GB)
echo "📦 Downloading ProPainter..."
if [ ! -f "propainter.pth" ]; then
    # Note: Replace with actual ProPainter download URL
    echo "⚠️  ProPainter URL placeholder - update with official release"
    # wget https://github.com/sczhou/ProPainter/releases/download/v0.1.0/propainter.pth
else
    echo "⏭️  ProPainter already exists"
fi

cd ..

echo ""
echo "✨ Checkpoint download complete!"
echo "📁 Models saved to: checkpoints/"
echo ""
echo "Next steps:"
echo "  1. pip install -r requirements.txt"
echo "  2. python app.py"
