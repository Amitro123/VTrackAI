"""
Audio Utilities for VTrackAI
Handles audio extraction, merging, format conversion, and waveform visualization.
"""

import subprocess
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import soundfile as sf
import librosa
import config


def extract_audio_from_video(video_path: str, output_path: str) -> bool:
    """
    Extract audio track from video file.
    
    Args:
        video_path: Path to video file
        output_path: Output audio path (.wav)
        
    Returns:
        True if successful
    """
    try:
        cmd = [
            'ffmpeg', '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # PCM 16-bit
            '-ar', str(config.AUDIO_SAMPLE_RATE),  # Sample rate
            '-ac', str(config.AUDIO_CHANNELS),  # Channels
            '-y',  # Overwrite
            output_path
        ]
        
        subprocess.run(cmd, check=True, capture_output=True)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e}")
        return False


def merge_audio_with_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    replace_audio: bool = True
) -> bool:
    """
    Merge audio track with video.
    
    Args:
        video_path: Path to video file
        audio_path: Path to audio file
        output_path: Output video path
        replace_audio: If True, replace original audio; if False, mix
        
    Returns:
        True if successful
    """
    try:
        if replace_audio:
            cmd = [
                'ffmpeg', '-i', video_path, '-i', audio_path,
                '-c:v', 'copy',  # Copy video codec
                '-map', '0:v:0',  # Video from first input
                '-map', '1:a:0',  # Audio from second input
                '-shortest',  # Match shortest duration
                '-y',
                output_path
            ]
        else:
            cmd = [
                'ffmpeg', '-i', video_path, '-i', audio_path,
                '-filter_complex', '[0:a][1:a]amix=inputs=2[a]',
                '-map', '0:v',
                '-map', '[a]',
                '-c:v', 'copy',
                '-shortest',
                '-y',
                output_path
            ]
        
        subprocess.run(cmd, check=True, capture_output=True)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error merging audio: {e}")
        return False


def load_audio(audio_path: str, sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """
    Load audio file.
    
    Args:
        audio_path: Path to audio file
        sr: Target sample rate (None = native)
        
    Returns:
        (audio_data, sample_rate) - audio_data shape: (channels, samples)
    """
    if sr is None:
        sr = config.AUDIO_SAMPLE_RATE
    
    audio, sample_rate = librosa.load(audio_path, sr=sr, mono=False)
    
    # Ensure stereo
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    
    return audio, sample_rate


def save_audio(audio_data: np.ndarray, output_path: str, sr: int = None) -> bool:
    """
    Save audio to file.
    
    Args:
        audio_data: Audio array (channels, samples)
        output_path: Output file path
        sr: Sample rate
        
    Returns:
        True if successful
    """
    if sr is None:
        sr = config.AUDIO_SAMPLE_RATE
    
    try:
        # Transpose to (samples, channels) for soundfile
        if audio_data.ndim == 2:
            audio_data = audio_data.T
        
        sf.write(output_path, audio_data, sr)
        return True
        
    except Exception as e:
        print(f"Error saving audio: {e}")
        return False


def convert_audio_format(input_path: str, output_path: str) -> bool:
    """
    Convert audio between formats.
    
    Args:
        input_path: Input audio file
        output_path: Output audio file (format determined by extension)
        
    Returns:
        True if successful
    """
    try:
        cmd = [
            'ffmpeg', '-i', input_path,
            '-ar', str(config.AUDIO_SAMPLE_RATE),
            '-ac', str(config.AUDIO_CHANNELS),
            '-y',
            output_path
        ]
        
        subprocess.run(cmd, check=True, capture_output=True)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error converting audio: {e}")
        return False


def normalize_audio(audio_data: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """
    Normalize audio to target dB level.
    
    Args:
        audio_data: Audio array
        target_db: Target level in dB
        
    Returns:
        Normalized audio
    """
    # Calculate current RMS
    rms = np.sqrt(np.mean(audio_data ** 2))
    
    if rms == 0:
        return audio_data
    
    # Convert target dB to linear scale
    target_linear = 10 ** (target_db / 20.0)
    
    # Calculate scaling factor
    scale = target_linear / rms
    
    # Apply scaling
    normalized = audio_data * scale
    
    # Clip to prevent clipping
    normalized = np.clip(normalized, -1.0, 1.0)
    
    return normalized


def get_audio_duration(audio_path: str) -> float:
    """
    Get audio duration in seconds.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Duration in seconds
    """
    try:
        audio, sr = librosa.load(audio_path, sr=None)
        return len(audio) / sr
    except Exception as e:
        print(f"Error getting audio duration: {e}")
        return 0.0


def generate_waveform_image(
    audio_path: str,
    output_path: str,
    width: int = 800,
    height: int = 200
) -> bool:
    """
    Generate waveform visualization.
    
    Args:
        audio_path: Path to audio file
        output_path: Output image path
        width: Image width
        height: Image height
        
    Returns:
        True if successful
    """
    try:
        import matplotlib.pyplot as plt
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=config.AUDIO_SAMPLE_RATE)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
        
        # Plot waveform
        time = np.arange(len(audio)) / sr
        ax.plot(time, audio, linewidth=0.5, color='#3498db')
        ax.fill_between(time, audio, alpha=0.3, color='#3498db')
        
        # Styling
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_xlim(0, time[-1])
        ax.set_ylim(-1, 1)
        ax.grid(True, alpha=0.3)
        
        # Save
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        return True
        
    except Exception as e:
        print(f"Error generating waveform: {e}")
        return False


def mix_audio_tracks(track1_path: str, track2_path: str, output_path: str, ratio: float = 0.5) -> bool:
    """
    Mix two audio tracks together.
    
    Args:
        track1_path: First audio track
        track2_path: Second audio track
        output_path: Output mixed audio
        ratio: Mix ratio (0.0 = all track1, 1.0 = all track2)
        
    Returns:
        True if successful
    """
    try:
        # Load both tracks
        audio1, sr1 = load_audio(track1_path)
        audio2, sr2 = load_audio(track2_path)
        
        # Resample if needed
        if sr1 != sr2:
            audio2 = librosa.resample(audio2, orig_sr=sr2, target_sr=sr1)
        
        # Match lengths
        min_len = min(audio1.shape[1], audio2.shape[1])
        audio1 = audio1[:, :min_len]
        audio2 = audio2[:, :min_len]
        
        # Mix
        mixed = audio1 * (1 - ratio) + audio2 * ratio
        
        # Save
        return save_audio(mixed, output_path, sr1)
        
    except Exception as e:
        print(f"Error mixing audio: {e}")
        return False
