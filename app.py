"""
VTrackAI - Semantic Video & Audio Editor
Main Gradio application with point-to-track, text-to-video, and advanced features.
"""

import gradio as gr
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Tuple
import config
from core import SAM2Tracker, SAMAudio, GroundingDINO, ProPainter
from utils import (
    validate_video, get_video_info, extract_frames,
    create_video_from_frames, extract_audio_from_video,
    merge_audio_with_video
)


class VTrackAIApp:
    """Main application class for VTrackAI."""
    
    def __init__(self):
        """Initialize VTrackAI application."""
        self.sam2_tracker = None
        self.sam_audio = None
        self.grounding_dino = None
        self.propainter = None
        
        # Lazy loading to save memory
        print("🚀 VTrackAI initialized (models will load on demand)")
    
    def _load_sam2(self):
        """Lazy load SAM 2 tracker."""
        if self.sam2_tracker is None:
            print("Loading SAM 2...")
            self.sam2_tracker = SAM2Tracker()
        return self.sam2_tracker
    
    def _load_sam_audio(self):
        """Lazy load SAM Audio."""
        if self.sam_audio is None:
            print("Loading SAM Audio...")
            self.sam_audio = SAMAudio()
        return self.sam_audio
    
    def _load_grounding_dino(self):
        """Lazy load Grounding DINO."""
        if self.grounding_dino is None:
            print("Loading Grounding DINO...")
            self.grounding_dino = GroundingDINO()
        return self.grounding_dino
    
    def _load_propainter(self):
        """Lazy load ProPainter."""
        if self.propainter is None:
            print("Loading ProPainter...")
            self.propainter = ProPainter()
        return self.propainter
    
    def process_point_to_track(
        self,
        video_path: str,
        frame_idx: int,
        point: Tuple[int, int],
        stem_type: str,
        progress=gr.Progress()
    ) -> Tuple[str, str, str]:
        """
        Process point-to-track workflow.
        
        Args:
            video_path: Path to uploaded video
            frame_idx: Frame index for initial click
            point: (x, y) coordinates of click
            stem_type: Audio stem to isolate
            progress: Gradio progress tracker
            
        Returns:
            (preview_video_path, output_video_path, output_audio_path)
        """
        try:
            progress(0, desc="Validating video...")
            
            # Validate video
            is_valid, msg = validate_video(video_path)
            if not is_valid:
                return None, None, f"❌ {msg}"
            
            progress(0.1, desc="Tracking object...")
            
            # Track object
            tracker = self._load_sam2()
            masks = tracker.track_from_point(video_path, point, frame_idx)
            
            progress(0.4, desc="Creating preview...")
            
            # Create preview with masks
            frames = extract_frames(video_path)
            preview_frames = []
            for idx, frame in enumerate(frames):
                if idx in masks:
                    overlay = tracker.get_mask_overlay(frame, masks[idx])
                    preview_frames.append(overlay)
                else:
                    preview_frames.append(frame)
            
            video_info = get_video_info(video_path)
            preview_path = str(config.OUTPUT_DIR / "preview.mp4")
            create_video_from_frames(preview_frames, preview_path, video_info['fps'])
            
            progress(0.6, desc="Isolating audio...")
            
            # Isolate audio stem
            sam_audio = self._load_sam_audio()
            audio_path = str(config.OUTPUT_DIR / f"{stem_type}.wav")
            sam_audio.process_video(video_path, stem_type, audio_path, masks)
            
            progress(0.8, desc="Merging video and audio...")
            
            # Merge processed audio with video
            output_path = str(config.OUTPUT_DIR / "output.mp4")
            merge_audio_with_video(video_path, audio_path, output_path)
            
            progress(1.0, desc="Complete!")
            
            return preview_path, output_path, audio_path
            
        except Exception as e:
            return None, None, f"❌ Error: {str(e)}"
    
    def process_text_to_video(
        self,
        video_path: str,
        text_prompt: str,
        action: str,
        stem_type: str,
        progress=gr.Progress()
    ) -> Tuple[str, str, str]:
        """
        Process text-to-video workflow.
        
        Args:
            video_path: Path to uploaded video
            text_prompt: Text description of object
            action: 'isolate' or 'remove'
            stem_type: Audio stem type (for isolate action)
            progress: Gradio progress tracker
            
        Returns:
            (preview_path, output_video_path, output_audio_path)
        """
        try:
            progress(0, desc="Validating video...")
            
            # Validate video
            is_valid, msg = validate_video(video_path)
            if not is_valid:
                return None, None, f"❌ {msg}"
            
            progress(0.1, desc="Detecting object from text...")
            
            # Detect object using Grounding DINO
            dino = self._load_grounding_dino()
            initial_mask = dino.get_initial_mask(video_path, text_prompt, frame_idx=0)
            
            if initial_mask is None:
                return None, None, f"❌ Could not detect '{text_prompt}'"
            
            progress(0.3, desc="Tracking object...")
            
            # Track object
            tracker = self._load_sam2()
            masks = tracker.track_from_mask(video_path, initial_mask, frame_idx=0)
            
            if action == "remove":
                progress(0.5, desc="Removing object...")
                
                # Inpaint to remove object
                propainter = self._load_propainter()
                output_path = str(config.OUTPUT_DIR / "inpainted.mp4")
                propainter.inpaint_video(video_path, masks, output_path)
                
                return None, output_path, None
            
            else:  # isolate
                progress(0.5, desc="Isolating audio...")
                
                # Isolate audio
                sam_audio = self._load_sam_audio()
                audio_path = str(config.OUTPUT_DIR / f"{stem_type}.wav")
                sam_audio.process_video(video_path, stem_type, audio_path, masks)
                
                progress(0.8, desc="Merging...")
                
                # Create output video
                output_path = str(config.OUTPUT_DIR / "output.mp4")
                merge_audio_with_video(video_path, audio_path, output_path)
                
                return None, output_path, audio_path
            
        except Exception as e:
            return None, None, f"❌ Error: {str(e)}"


def create_ui():
    """Create Gradio UI."""
    
    app = VTrackAIApp()
    
    with gr.Blocks(title="VTrackAI - Semantic Video & Audio Editor", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎬 VTrackAI - Semantic Video & Audio Editor
        
        **Click any object → Isolate its sound → Remove or enhance seamlessly.**
        
        Upload a video (≤10s, 480p) and use point-to-track or text prompts to edit video and audio.
        """)
        
        with gr.Tabs():
            # Tab 1: Point-to-Track
            with gr.Tab("🎯 Point-to-Track"):
                gr.Markdown("Click on an object in the video to track it and isolate its audio.")
                
                with gr.Row():
                    with gr.Column():
                        video_input_pt = gr.Video(label="Upload Video (≤10s, 480p)")
                        frame_slider = gr.Slider(0, 100, value=0, step=1, label="Initial Frame")
                        
                        # Interactive image for clicking
                        click_image = gr.Image(label="Click on Object", type="numpy")
                        click_point = gr.Textbox(label="Click Coordinates (auto-filled)", interactive=False)
                        
                        stem_selector = gr.Dropdown(
                            choices=config.AUDIO_STEMS,
                            value="drums",
                            label="Audio Stem to Isolate"
                        )
                        
                        process_btn_pt = gr.Button("🚀 Process", variant="primary")
                    
                    with gr.Column():
                        preview_video_pt = gr.Video(label="Preview (with masks)")
                        output_video_pt = gr.Video(label="Output Video")
                        output_audio_pt = gr.Audio(label="Isolated Audio")
                
                # TODO: Add click event handler for interactive image
                # This would update click_point and trigger processing
            
            # Tab 2: Text-to-Video
            with gr.Tab("💬 Text-to-Video"):
                gr.Markdown("Describe an object with text to automatically detect and process it.")
                
                with gr.Row():
                    with gr.Column():
                        video_input_tv = gr.Video(label="Upload Video (≤10s, 480p)")
                        text_prompt = gr.Textbox(
                            label="Text Prompt",
                            placeholder="e.g., 'the guitarist', 'drums', 'person in red shirt'"
                        )
                        
                        action_selector = gr.Radio(
                            choices=["isolate", "remove"],
                            value="isolate",
                            label="Action"
                        )
                        
                        stem_selector_tv = gr.Dropdown(
                            choices=config.AUDIO_STEMS,
                            value="drums",
                            label="Audio Stem (for isolate)",
                            visible=True
                        )
                        
                        process_btn_tv = gr.Button("🚀 Process", variant="primary")
                    
                    with gr.Column():
                        preview_video_tv = gr.Video(label="Detection Preview")
                        output_video_tv = gr.Video(label="Output Video")
                        output_audio_tv = gr.Audio(label="Isolated Audio")
                
                # Show/hide stem selector based on action
                action_selector.change(
                    lambda x: gr.update(visible=(x == "isolate")),
                    inputs=[action_selector],
                    outputs=[stem_selector_tv]
                )
            
            # Tab 3: Advanced
            with gr.Tab("⚙️ Advanced"):
                gr.Markdown("Advanced options and batch processing.")
                
                gr.Markdown("### GPU Information")
                gpu_info = gr.Textbox(
                    value=str(config.get_device_info()),
                    label="Device Info",
                    interactive=False
                )
                
                gr.Markdown("### Model Status")
                checkpoint_status = gr.Textbox(
                    value="✅ Ready" if config.validate_checkpoints() else "❌ Missing checkpoints",
                    label="Checkpoints",
                    interactive=False
                )
        
        gr.Markdown("""
        ---
        ### 📚 Tech Stack
        - **Segmentation**: SAM 2 (Meta)
        - **Audio**: SAM Audio / Demucs
        - **Text Grounding**: Grounding DINO
        - **Inpainting**: ProPainter / OpenCV
        
        ### 🧪 MVP Constraints
        - Video: ≤10s, 480p
        - GPU: 12GB+ VRAM recommended
        - Audio: 4 stems (drums/vocals/bass/other)
        """)
    
    return demo


def main():
    """Main entry point."""
    print("=" * 60)
    print("🎬 VTrackAI - Semantic Video & Audio Editor")
    print("=" * 60)
    
    # Validate checkpoints
    if not config.validate_checkpoints():
        print("\n⚠️  Some checkpoints are missing!")
        print("Run: bash checkpoints/download_ckpts.sh")
        print("\nContinuing anyway (some features may not work)...\n")
    
    # Show device info
    device_info = config.get_device_info()
    print(f"\n📊 Device: {device_info['name']}")
    if device_info['device'] == 'cuda':
        print(f"   Memory: {device_info['memory_total']:.1f}GB total")
    print()
    
    # Create and launch UI
    demo = create_ui()
    demo.launch(
        server_port=config.GRADIO_SERVER_PORT,
        share=config.GRADIO_SHARE,
        show_error=True
    )


if __name__ == "__main__":
    main()
