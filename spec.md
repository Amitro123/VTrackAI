# VTrackAI Technical Specification

## Overview

VTrackAI is a semantic video & audio editor that combines state-of-the-art AI models for video object tracking, audio stem isolation, text-based grounding, and video inpainting into a unified Gradio interface.

## Architecture

### System Components

```mermaid
graph TB
    UI[Gradio UI] --> SAM2[SAM 2 Tracker]
    UI --> DINO[Grounding DINO]
    UI --> AUDIO[SAM Audio]
    UI --> PAINT[ProPainter]
    
    DINO --> SAM2
    SAM2 --> AUDIO
    SAM2 --> PAINT
    
    SAM2 --> GPU[GPU Memory Manager]
    AUDIO --> GPU
    PAINT --> GPU
    DINO --> GPU
```

### Data Flow

1. **Point-to-Track Mode**
   - User uploads video → Frame extraction
   - User clicks object → SAM 2 generates initial mask
   - SAM 2 propagates mask across frames
   - User selects audio stem → SAM Audio isolates
   - Output: Tracked video + isolated audio

2. **Text-to-Video Mode**
   - User uploads video + text prompt
   - Grounding DINO detects object bounding box
   - Bounding box → SAM 2 for mask generation
   - SAM 2 tracks across frames
   - Optional: ProPainter removes object
   - Output: Processed video

## Core Components

### SAM 2 Tracker (`core/sam2_tracker.py`)

**Purpose**: Track objects across video frames using point or mask initialization.

**Key Methods**:
- `__init__(checkpoint_path, device)` - Load SAM 2 model
- `track_from_point(video_path, point, frame_idx)` - Initialize from click
- `track_from_mask(video_path, mask)` - Initialize from mask
- `get_masks()` - Return frame-by-frame segmentation

**Performance**:
- Memory: ~4GB VRAM for base model
- Speed: ~2-3 FPS on A10G GPU
- Input: 480p video, max 10s (300 frames @ 30fps)

### SAM Audio (`core/sam_audio.py`)

**Purpose**: Isolate audio stems based on visual object selection.

**Key Methods**:
- `__init__(checkpoint_path)` - Load SAM Audio model
- `isolate_stem(audio_path, stem_type)` - Extract drums/vocals/bass/other
- `associate_with_mask(audio_path, masks, stem_type)` - Link audio to visual

**Stem Types**:
- `drums` - Percussion instruments
- `vocals` - Voice/singing
- `bass` - Bass guitar/low frequencies
- `other` - Everything else

**Performance**:
- Memory: ~2GB VRAM
- Speed: Real-time for 10s audio
- Quality: 44.1kHz, stereo output

### Grounding DINO (`core/grounding_dino.py`)

**Purpose**: Convert text prompts to bounding boxes for object detection.

**Key Methods**:
- `__init__(checkpoint_path, config_path)` - Load model
- `detect_from_text(image, text_prompt)` - Text → bounding box
- `get_initial_mask(video_path, text, frame_idx)` - Integration with SAM 2

**Examples**:
- "the guitarist" → Bounding box around guitarist
- "drums" → Bounding box around drum kit
- "person in red shirt" → Specific person detection

**Performance**:
- Memory: ~1GB VRAM
- Speed: ~100ms per frame
- Confidence threshold: 0.3 (configurable)

### ProPainter (`core/propainter.py`)

**Purpose**: Remove objects from video with temporal consistency.

**Key Methods**:
- `__init__(checkpoint_path)` - Load inpainting model
- `inpaint_video(video_path, masks)` - Remove object seamlessly
- `set_quality(mode)` - 'fast' or 'high_quality'

**Performance**:
- Memory: ~5GB VRAM
- Speed: ~1 FPS (high quality), ~3 FPS (fast)
- Quality: Temporal consistency across frames

## Gradio UI (`app.py`)

### Tab 1: Point-to-Track

**Inputs**:
- Video upload (max 10s, 480p)
- Frame slider (select initial frame)
- Interactive image (click to select object)
- Stem selector (dropdown: drums/vocals/bass/other)

**Outputs**:
- Preview video with mask overlay
- Processed video download
- Isolated audio download

### Tab 2: Text-to-Video

**Inputs**:
- Video upload
- Text prompt (e.g., "mute the guitarist")
- Action selector (isolate/remove)

**Outputs**:
- Detected object preview
- Processed video download
- Audio download (if isolate selected)

### Tab 3: Advanced

**Inputs**:
- Manual mask upload
- Quality settings (fast/high)
- Batch processing options

**Outputs**:
- Batch results download

## Configuration (`config.py`)

```python
# Model paths
SAM2_CHECKPOINT = "checkpoints/sam2_base.pt"
SAM_AUDIO_CHECKPOINT = "checkpoints/sam_audio.pt"
GROUNDING_DINO_CONFIG = "checkpoints/GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = "checkpoints/groundingdino_swint_ogc.pth"
PROPAINTER_CHECKPOINT = "checkpoints/propainter.pth"

# GPU settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_VRAM_GB = 12

# Video constraints
MAX_VIDEO_DURATION = 10  # seconds
MAX_RESOLUTION = (854, 480)  # 480p
SUPPORTED_FORMATS = ['.mp4', '.avi', '.mov']

# Audio settings
AUDIO_SAMPLE_RATE = 44100
AUDIO_STEMS = ['drums', 'vocals', 'bass', 'other']

# Processing
TEMP_DIR = "temp/"
OUTPUT_DIR = "outputs/"
```

## Performance Requirements

### GPU Memory Budget (12GB Total)
- SAM 2: 4GB
- SAM Audio: 2GB
- Grounding DINO: 1GB
- ProPainter: 5GB
- **Total**: 12GB (tight fit, sequential processing required)

### Processing Pipeline
1. Load Grounding DINO (if text mode) → Detect → Unload
2. Load SAM 2 → Track → Keep in memory
3. Load SAM Audio → Isolate → Unload
4. Load ProPainter (if removal) → Inpaint → Unload

### Expected Performance (A10G GPU)
- Point-to-track: ~60s for 10s video
- Text-to-video: ~90s for 10s video
- Inpainting: +60s additional

## Error Handling

### Video Validation
- Check duration ≤ 10s
- Check resolution ≤ 480p
- Check format in supported list
- Check file size < 100MB

### GPU Memory Management
- Monitor VRAM usage
- Unload models when not needed
- Clear cache between operations
- Fallback to CPU if OOM (with warning)

### User Feedback
- Progress bars for long operations
- Clear error messages
- Validation before processing
- Estimated time remaining

## Testing Strategy

### Unit Tests
- `tests/test_sam2_tracker.py` - Tracking accuracy
- `tests/test_sam_audio.py` - Audio isolation quality
- `tests/test_grounding_dino.py` - Detection accuracy
- `tests/test_propainter.py` - Inpainting quality

### Integration Tests
- `tests/test_integration.py` - End-to-end workflows
- `tests/test_gpu_memory.py` - Memory usage validation
- `tests/test_ui.py` - Gradio interface testing

### Performance Benchmarks
- Processing time for 10s video
- GPU memory peak usage
- Audio-visual sync accuracy

## Deployment

### Local Development
```bash
python app.py
# Opens http://localhost:7860
```

### Production Considerations
- GPU instance required (A10G/T4 minimum)
- Docker container for dependencies
- Model checkpoint caching
- Queue system for multiple users
- Rate limiting for API endpoints

## Future Enhancements

1. **Real-time Processing** - Optimize for live video
2. **Multi-object Tracking** - Track multiple objects simultaneously
3. **Custom Audio Models** - Train on specific instruments
4. **Cloud Deployment** - AWS/GCP GPU instances
5. **API Endpoints** - REST API for programmatic access
