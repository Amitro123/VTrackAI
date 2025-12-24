"""
Video Utilities for VTrackAI
Handles video validation, frame extraction, encoding/decoding, and thumbnails.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import config


def validate_video(video_path: str) -> Tuple[bool, str]:
    """
    Validate video meets VTrackAI constraints.
    
    Args:
        video_path: Path to video file
        
    Returns:
        (is_valid, error_message)
    """
    video_path = Path(video_path)
    
    # Check file exists
    if not video_path.exists():
        return False, "Video file not found"
    
    # Check file extension
    if video_path.suffix.lower() not in config.SUPPORTED_VIDEO_FORMATS:
        return False, f"Unsupported format. Use: {', '.join(config.SUPPORTED_VIDEO_FORMATS)}"
    
    # Check file size
    size_mb = video_path.stat().st_size / (1024 * 1024)
    if size_mb > config.MAX_VIDEO_SIZE_MB:
        return False, f"Video too large ({size_mb:.1f}MB). Max: {config.MAX_VIDEO_SIZE_MB}MB"
    
    # Open video and check properties
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, "Could not open video file"
    
    try:
        # Check duration
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        
        if duration > config.MAX_VIDEO_DURATION:
            return False, f"Video too long ({duration:.1f}s). Max: {config.MAX_VIDEO_DURATION}s"
        
        # Check resolution
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        max_w, max_h = config.MAX_RESOLUTION
        
        if width > max_w or height > max_h:
            return False, f"Resolution too high ({width}x{height}). Max: {max_w}x{max_h}"
        
        return True, "Valid"
        
    finally:
        cap.release()


def extract_frames(video_path: str, output_dir: Optional[str] = None) -> List[np.ndarray]:
    """
    Extract all frames from video.
    
    Args:
        video_path: Path to video file
        output_dir: Optional directory to save frames as images
        
    Returns:
        List of frames as numpy arrays (H, W, C)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            
            # Optionally save to disk
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(exist_ok=True, parents=True)
                frame_path = output_path / f"frame_{len(frames):04d}.jpg"
                cv2.imwrite(str(frame_path), frame)
        
        return frames
        
    finally:
        cap.release()


def get_frame_at_index(video_path: str, frame_idx: int) -> Optional[np.ndarray]:
    """
    Extract a specific frame from video.
    
    Args:
        video_path: Path to video file
        frame_idx: Frame index (0-based)
        
    Returns:
        Frame as numpy array (H, W, C) in RGB, or None if invalid
    """
    cap = cv2.VideoCapture(video_path)
    
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None
        
    finally:
        cap.release()


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with fps, frame_count, duration, width, height
    """
    cap = cv2.VideoCapture(video_path)
    
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        return {
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}"
        }
        
    finally:
        cap.release()


def create_video_from_frames(
    frames: List[np.ndarray],
    output_path: str,
    fps: float = 30.0,
    codec: str = "mp4v"
) -> bool:
    """
    Create video from list of frames.
    
    Args:
        frames: List of frames as numpy arrays (H, W, C) in RGB
        output_path: Output video path
        fps: Frames per second
        codec: Video codec (mp4v, avc1, etc.)
        
    Returns:
        True if successful
    """
    if not frames:
        return False
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    try:
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        return True
        
    finally:
        out.release()


def generate_thumbnail(video_path: str, output_path: str, frame_idx: int = 0) -> bool:
    """
    Generate thumbnail from video frame.
    
    Args:
        video_path: Path to video file
        output_path: Output image path
        frame_idx: Frame index to use (default: first frame)
        
    Returns:
        True if successful
    """
    frame = get_frame_at_index(video_path, frame_idx)
    
    if frame is not None:
        # Convert RGB to BGR for saving
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, frame_bgr)
        return True
    
    return False


def resize_video(video_path: str, output_path: str, target_resolution: Tuple[int, int]) -> bool:
    """
    Resize video to target resolution.
    
    Args:
        video_path: Input video path
        output_path: Output video path
        target_resolution: (width, height)
        
    Returns:
        True if successful
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    width, height = target_resolution
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            resized = cv2.resize(frame, (width, height))
            out.write(resized)
        
        return True
        
    finally:
        cap.release()
        out.release()
