# 🎬 VTrackAI - Semantic Video & Audio Editor

[![SAM 2](https://img.shields.io/badge/SAM%202-Meta-blue?logo=facebook)](https://github.com/facebookresearch/sam2)
[![SAM Audio](https://img.shields.io/badge/SAM%20Audio-Meta-green?logo=facebook)](https://ai.meta.com/sam-audio/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-green?logo=gradio)](https://gradio.app/)

**Click any object → Isolate its sound → Remove or enhance seamlessly.**

## 🌟 Key Features
- **Point-to-Track**: Click drums → Track across entire video
- **Text-to-Video**: "Mute the guitarist" → Auto-detect & process
- **Object Audio**: Isolate drums/vocals based on visual selection
- **AI Inpainting**: Seamlessly remove objects from video

## 🏗️ Project Structure
```
VTrackAI/
├── assets/                 # Demo videos & GIFs
├── checkpoints/            # SAM 2 + SAM Audio models
│   └── download_ckpts.sh
├── core/
│   ├── sam2_tracker.py     # Video object tracking
│   ├── sam_audio.py        # Audio stem isolation
│   ├── grounding_dino.py   # Text → Bounding Box
│   └── propainter.py       # Video inpainting
├── app.py                  # Gradio UI
├── requirements.txt
├── project_spec.md
├── .cursorrules
└── README.md

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- CUDA-capable GPU with 12GB+ VRAM (A10G/T4 or better)
- FFmpeg installed on your system

### Installation
```bash
# Clone the repository
git clone https://github.com/Amitro123/VTrackAI.git
cd VTrackAI

# Install dependencies
pip install -r requirements.txt

# Download model checkpoints (~10GB)
bash checkpoints/download_ckpts.sh

# Run the application
python app.py
```

**Open http://localhost:7860** - Upload 10s video → Click object → Magic ✨

### Current Status
✅ **Implemented**:
- Project infrastructure and configuration
- SAM 2 tracker (point-to-track & mask-to-track)
- SAM Audio with Demucs fallback (4-stem separation)
- Grounding DINO (text-to-bounding-box)
- ProPainter with OpenCV inpainting fallback
- Gradio UI with 3 tabs (Point-to-Track, Text-to-Video, Advanced)
- Video/Audio utilities
- Basic test suite

⚠️ **Note**: Some models (SAM Audio, ProPainter) use fallback implementations as official releases are pending.

## 🛠️ Tech Stack
| Component | Technology |
|-----------|------------|
| Segmentation | SAM 2 (Meta) |
| Audio | SAM Audio (Meta) |
| Text Grounding | Grounding DINO |
| Inpainting | ProPainter |
| UI | Gradio + FastAPI |

## 📱 Demo Workflow
1. Upload band video (10s, 480p)
2. Click drummer → SAM 2 tracks across frames
3. "Isolate drums" → Audio stem extracted
4. Download processed video + audio

## 🧪 MVP Constraints
- Video: ≤10s, 480p
- GPU: 12GB+ VRAM (A10G/T4)
- Audio: 4 stems (drums/vocals/bass/other)

## 🔮 Roadmap
- [x] SAM 2 Point-to-Mask
- [ ] Text prompts (Grounding DINO)
- [ ] Audio isolation (SAM Audio)
- [ ] Video inpainting
- [ ] Real-time processing

## 📄 License
MIT
