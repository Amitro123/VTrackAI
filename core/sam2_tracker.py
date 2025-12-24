"""
SAM 2 Video Object Tracker
Implements video object tracking using Meta's Segment Anything Model 2.
"""

import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm
import config
from utils import extract_frames, get_video_info


class SAM2Tracker:
    """
    SAM 2 video object tracker.
    Tracks objects across video frames from point or mask initialization.
    """
    
    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize SAM 2 tracker.
        
        Args:
            checkpoint_path: Path to SAM 2 checkpoint (default: from config)
            device: Device to use ('cuda' or 'cpu', default: from config)
        """
        self.checkpoint_path = checkpoint_path or str(config.SAM2_CHECKPOINT)
        self.device = device or config.DEVICE
        self.model = None
        self.predictor = None
        
        self._load_model()
    
    def _load_model(self):
        """Load SAM 2 model from checkpoint."""
        try:
            # Import SAM 2 (will be available after pip install)
            from sam2.build_sam import build_sam2_video_predictor
            
            print(f"Loading SAM 2 model from {self.checkpoint_path}...")
            
            # Build predictor
            self.predictor = build_sam2_video_predictor(
                config_file="sam2_hiera_b+.yaml",  # Base+ config
                ckpt_path=self.checkpoint_path,
                device=self.device
            )
            
            # Enable half precision if configured
            if config.ENABLE_HALF_PRECISION and self.device == "cuda":
                self.predictor.half()
            
            print(f"✅ SAM 2 loaded on {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading SAM 2: {e}")
            print("Make sure SAM 2 is installed: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
            raise
    
    def track_from_point(
        self,
        video_path: str,
        point: Tuple[int, int],
        frame_idx: int = 0,
        label: int = 1
    ) -> Dict[int, np.ndarray]:
        """
        Track object from a single point click.
        
        Args:
            video_path: Path to video file
            point: (x, y) coordinates of click
            frame_idx: Frame index where point is clicked
            label: Point label (1=foreground, 0=background)
            
        Returns:
            Dictionary mapping frame_idx -> mask (H, W) boolean array
        """
        print(f"🎯 Tracking from point {point} at frame {frame_idx}...")
        
        # Extract frames
        frames = extract_frames(video_path)
        
        if frame_idx >= len(frames):
            raise ValueError(f"Frame index {frame_idx} out of range (video has {len(frames)} frames)")
        
        # Initialize predictor with video
        inference_state = self.predictor.init_state(video_path=video_path)
        
        # Add point prompt on the specified frame
        points = np.array([[point[0], point[1]]], dtype=np.float32)
        labels = np.array([label], dtype=np.int32)
        
        _, out_obj_ids, out_mask_logits = self.predictor.add_new_points(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=1,
            points=points,
            labels=labels,
        )
        
        # Propagate masks across all frames
        masks = {}
        
        print("🔄 Propagating masks across frames...")
        for frame_idx, obj_ids, mask_logits in tqdm(
            self.predictor.propagate_in_video(inference_state),
            total=len(frames),
            desc="Tracking"
        ):
            # Get mask for object ID 1
            if 1 in obj_ids:
                idx = obj_ids.index(1)
                mask = (mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                masks[frame_idx] = mask
        
        print(f"✅ Tracked across {len(masks)} frames")
        return masks
    
    def track_from_mask(
        self,
        video_path: str,
        initial_mask: np.ndarray,
        frame_idx: int = 0
    ) -> Dict[int, np.ndarray]:
        """
        Track object from an initial mask.
        
        Args:
            video_path: Path to video file
            initial_mask: Initial binary mask (H, W)
            frame_idx: Frame index of the initial mask
            
        Returns:
            Dictionary mapping frame_idx -> mask (H, W) boolean array
        """
        print(f"🎭 Tracking from mask at frame {frame_idx}...")
        
        # Extract frames
        frames = extract_frames(video_path)
        
        # Initialize predictor with video
        inference_state = self.predictor.init_state(video_path=video_path)
        
        # Add mask prompt
        mask_tensor = torch.from_numpy(initial_mask).float().unsqueeze(0).to(self.device)
        
        _, out_obj_ids, out_mask_logits = self.predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=1,
            mask=mask_tensor,
        )
        
        # Propagate masks
        masks = {}
        
        print("🔄 Propagating masks across frames...")
        for frame_idx, obj_ids, mask_logits in tqdm(
            self.predictor.propagate_in_video(inference_state),
            total=len(frames),
            desc="Tracking"
        ):
            if 1 in obj_ids:
                idx = obj_ids.index(1)
                mask = (mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                masks[frame_idx] = mask
        
        print(f"✅ Tracked across {len(masks)} frames")
        return masks
    
    def get_mask_overlay(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Create visualization of mask overlaid on frame.
        
        Args:
            frame: RGB frame (H, W, 3)
            mask: Binary mask (H, W)
            color: RGB color for mask
            alpha: Transparency (0=transparent, 1=opaque)
            
        Returns:
            Frame with mask overlay (H, W, 3)
        """
        overlay = frame.copy()
        
        # Create colored mask
        colored_mask = np.zeros_like(frame)
        colored_mask[mask] = color
        
        # Blend
        overlay = cv2.addWeighted(overlay, 1 - alpha, colored_mask, alpha, 0)
        
        return overlay
    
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
    import cv2
    
    # Initialize tracker
    tracker = SAM2Tracker()
    
    # Track from point
    video_path = "assets/demo.mp4"
    point = (320, 240)  # Center of 640x480 frame
    
    masks = tracker.track_from_point(video_path, point, frame_idx=0)
    
    # Visualize first frame
    frames = extract_frames(video_path)
    overlay = tracker.get_mask_overlay(frames[0], masks[0])
    
    cv2.imwrite("outputs/tracking_preview.jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print("Preview saved to outputs/tracking_preview.jpg")
