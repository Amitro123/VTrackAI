"""
SAM Audio - Audio Stem Isolation
Isolates audio stems (drums, vocals, bass, other) based on visual object selection.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import config
from utils import load_audio, save_audio, extract_audio_from_video


class SAMAudio:
    """
    SAM Audio stem isolation.
    Isolates specific audio stems from mixed audio tracks.
    """
    
    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize SAM Audio.
        
        Args:
            checkpoint_path: Path to SAM Audio checkpoint (default: from config)
            device: Device to use ('cuda' or 'cpu', default: from config)
        """
        self.checkpoint_path = checkpoint_path or str(config.SAM_AUDIO_CHECKPOINT)
        self.device = device or config.DEVICE
        self.model = None
        
        # For MVP, we'll use a simpler stem separation library
        # SAM Audio is not yet publicly released, so we use demucs as fallback
        self.use_demucs = True
        
        if self.use_demucs:
            self._load_demucs()
        else:
            self._load_sam_audio()
    
    def _load_demucs(self):
        """Load Demucs model for stem separation (fallback)."""
        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            
            print("Loading Demucs model for audio separation...")
            self.model = get_model('htdemucs')
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Demucs loaded on {self.device}")
            
        except ImportError:
            print("⚠️  Demucs not installed. Install with: pip install demucs")
            print("Falling back to basic audio processing")
            self.model = None
    
    def _load_sam_audio(self):
        """Load SAM Audio model (when available)."""
        # Placeholder for future SAM Audio integration
        print("⚠️  SAM Audio not yet publicly available")
        print("Using Demucs as fallback for stem separation")
        self._load_demucs()
    
    def isolate_stem(
        self,
        audio_path: str,
        stem_type: str,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Isolate a specific audio stem.
        
        Args:
            audio_path: Path to audio file
            stem_type: Type of stem ('drums', 'vocals', 'bass', 'other')
            output_path: Optional path to save isolated stem
            
        Returns:
            Isolated audio stem as numpy array (channels, samples)
        """
        if stem_type not in config.AUDIO_STEMS:
            raise ValueError(f"Invalid stem type. Choose from: {config.AUDIO_STEMS}")
        
        print(f"🎵 Isolating {stem_type} from audio...")
        
        if self.model is None:
            print("⚠️  No model loaded, returning original audio")
            audio, sr = load_audio(audio_path)
            return audio
        
        # Load audio
        audio, sr = load_audio(audio_path, sr=44100)
        
        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        
        # Add batch dimension if needed
        if audio_tensor.dim() == 2:
            audio_tensor = audio_tensor.unsqueeze(0)
        
        # Apply model
        with torch.no_grad():
            from demucs.apply import apply_model
            sources = apply_model(self.model, audio_tensor, device=self.device)
        
        # Demucs returns: [batch, stems, channels, samples]
        # Stems order: drums, bass, other, vocals
        stem_map = {
            'drums': 0,
            'bass': 1,
            'other': 2,
            'vocals': 3
        }
        
        stem_idx = stem_map[stem_type]
        isolated = sources[0, stem_idx].cpu().numpy()
        
        # Save if output path provided
        if output_path:
            save_audio(isolated, output_path, sr)
            print(f"✅ Saved isolated {stem_type} to {output_path}")
        
        return isolated
    
    def isolate_all_stems(
        self,
        audio_path: str,
        output_dir: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Isolate all audio stems.
        
        Args:
            audio_path: Path to audio file
            output_dir: Optional directory to save all stems
            
        Returns:
            Dictionary mapping stem_type -> audio array
        """
        print("🎵 Isolating all stems...")
        
        stems = {}
        
        for stem_type in config.AUDIO_STEMS:
            output_path = None
            if output_dir:
                output_dir_path = Path(output_dir)
                output_dir_path.mkdir(exist_ok=True, parents=True)
                output_path = str(output_dir_path / f"{stem_type}.wav")
            
            stems[stem_type] = self.isolate_stem(audio_path, stem_type, output_path)
        
        print(f"✅ Isolated {len(stems)} stems")
        return stems
    
    def associate_with_mask(
        self,
        audio_path: str,
        masks: Dict[int, np.ndarray],
        stem_type: str,
        video_fps: float = 30.0
    ) -> np.ndarray:
        """
        Associate audio stem with visual object masks.
        
        This is a simplified version - in a full implementation,
        this would use temporal alignment and visual-audio correlation.
        
        Args:
            audio_path: Path to audio file
            masks: Dictionary of frame_idx -> mask
            stem_type: Type of stem to isolate
            video_fps: Video frame rate
            
        Returns:
            Isolated audio stem
        """
        # For MVP, we just isolate the stem without visual correlation
        # Full implementation would analyze mask motion and correlate with audio
        
        print(f"🎭 Associating {stem_type} with visual masks...")
        
        isolated = self.isolate_stem(audio_path, stem_type)
        
        # TODO: Implement visual-audio correlation
        # - Analyze mask motion patterns
        # - Correlate with audio frequency/amplitude
        # - Apply adaptive filtering based on visual presence
        
        return isolated
    
    def process_video(
        self,
        video_path: str,
        stem_type: str,
        output_audio_path: str,
        masks: Optional[Dict[int, np.ndarray]] = None
    ) -> bool:
        """
        Process video to extract and isolate audio stem.
        
        Args:
            video_path: Path to video file
            stem_type: Type of stem to isolate
            output_audio_path: Output path for isolated audio
            masks: Optional masks for visual-audio correlation
            
        Returns:
            True if successful
        """
        # Extract audio from video
        temp_audio = config.TEMP_DIR / "temp_audio.wav"
        
        from utils import extract_audio_from_video
        if not extract_audio_from_video(video_path, str(temp_audio)):
            print("❌ Failed to extract audio from video")
            return False
        
        # Isolate stem
        if masks:
            isolated = self.associate_with_mask(str(temp_audio), masks, stem_type)
        else:
            isolated = self.isolate_stem(str(temp_audio), stem_type)
        
        # Save
        save_audio(isolated, output_audio_path)
        
        # Cleanup
        temp_audio.unlink(missing_ok=True)
        
        print(f"✅ Processed video audio: {output_audio_path}")
        return True
    
    def clear_cache(self):
        """Clear GPU cache to free memory."""
        if self.device == "cuda":
            torch.cuda.empty_cache()
            print("🧹 GPU cache cleared")
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        self.clear_cache()


# Example usage
if __name__ == "__main__":
    # Initialize SAM Audio
    sam_audio = SAMAudio()
    
    # Isolate drums from audio
    audio_path = "assets/demo_audio.wav"
    drums = sam_audio.isolate_stem(audio_path, "drums", "outputs/drums.wav")
    
    # Isolate all stems
    all_stems = sam_audio.isolate_all_stems(audio_path, "outputs/stems/")
    
    print("Audio stem isolation complete!")
