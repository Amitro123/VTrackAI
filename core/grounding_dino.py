"""
Grounding DINO - Text to Bounding Box
Converts text prompts to object bounding boxes for detection.
"""

import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image
import config


class GroundingDINO:
    """
    Grounding DINO for text-based object detection.
    Converts text prompts like "the guitarist" to bounding boxes.
    """
    
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize Grounding DINO.
        
        Args:
            checkpoint_path: Path to Grounding DINO checkpoint
            config_path: Path to config file
            device: Device to use ('cuda' or 'cpu')
        """
        self.checkpoint_path = checkpoint_path or str(config.GROUNDING_DINO_CHECKPOINT)
        self.config_path = config_path or str(config.GROUNDING_DINO_CONFIG)
        self.device = device or config.DEVICE
        self.model = None
        
        self._load_model()
    
    def _load_model(self):
        """Load Grounding DINO model."""
        try:
            from groundingdino.util.inference import load_model
            
            print(f"Loading Grounding DINO from {self.checkpoint_path}...")
            
            self.model = load_model(
                model_config_path=self.config_path,
                model_checkpoint_path=self.checkpoint_path,
                device=self.device
            )
            
            print(f"✅ Grounding DINO loaded on {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading Grounding DINO: {e}")
            print("Make sure Grounding DINO is installed:")
            print("  pip install git+https://github.com/IDEA-Research/GroundingDINO.git")
            raise
    
    def detect_from_text(
        self,
        image: np.ndarray,
        text_prompt: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None
    ) -> List[Tuple[np.ndarray, float, str]]:
        """
        Detect objects from text prompt.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            text_prompt: Text description (e.g., "the guitarist")
            box_threshold: Confidence threshold for boxes
            text_threshold: Confidence threshold for text
            
        Returns:
            List of (bbox, confidence, label) tuples
            bbox is [x1, y1, x2, y2] in pixel coordinates
        """
        if box_threshold is None:
            box_threshold = config.GROUNDING_DINO_BOX_THRESHOLD
        if text_threshold is None:
            text_threshold = config.GROUNDING_DINO_TEXT_THRESHOLD
        
        print(f"🔍 Detecting '{text_prompt}' in image...")
        
        try:
            from groundingdino.util.inference import predict
            from groundingdino.util import box_ops
            
            # Convert numpy to PIL
            image_pil = Image.fromarray(image)
            
            # Run detection
            boxes, logits, phrases = predict(
                model=self.model,
                image=image_pil,
                caption=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                device=self.device
            )
            
            # Convert boxes from normalized to pixel coordinates
            h, w = image.shape[:2]
            boxes_pixel = boxes * torch.tensor([w, h, w, h], device=boxes.device)
            
            # Convert to xyxy format
            boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes_pixel)
            
            # Prepare results
            results = []
            for box, logit, phrase in zip(boxes_xyxy, logits, phrases):
                bbox = box.cpu().numpy()
                confidence = logit.item()
                results.append((bbox, confidence, phrase))
            
            print(f"✅ Found {len(results)} detections")
            return results
            
        except Exception as e:
            print(f"❌ Detection error: {e}")
            return []
    
    def get_initial_mask(
        self,
        video_path: str,
        text_prompt: str,
        frame_idx: int = 0
    ) -> Optional[np.ndarray]:
        """
        Get initial mask from text prompt for SAM 2 tracking.
        
        Args:
            video_path: Path to video file
            text_prompt: Text description of object
            frame_idx: Frame index to detect in
            
        Returns:
            Binary mask (H, W) or None if no detection
        """
        from utils import get_frame_at_index
        
        # Get frame
        frame = get_frame_at_index(video_path, frame_idx)
        if frame is None:
            print(f"❌ Could not read frame {frame_idx}")
            return None
        
        # Detect objects
        detections = self.detect_from_text(frame, text_prompt)
        
        if not detections:
            print(f"❌ No objects found for '{text_prompt}'")
            return None
        
        # Use highest confidence detection
        best_bbox, best_conf, best_label = max(detections, key=lambda x: x[1])
        
        print(f"✅ Best detection: '{best_label}' (confidence: {best_conf:.2f})")
        
        # Convert bbox to mask
        mask = self._bbox_to_mask(best_bbox, frame.shape[:2])
        
        return mask
    
    def _bbox_to_mask(self, bbox: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Convert bounding box to binary mask.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            image_shape: (height, width)
            
        Returns:
            Binary mask (H, W)
        """
        h, w = image_shape
        mask = np.zeros((h, w), dtype=bool)
        
        x1, y1, x2, y2 = bbox.astype(int)
        
        # Clip to image bounds
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        
        # Fill bbox region
        mask[y1:y2, x1:x2] = True
        
        return mask
    
    def visualize_detections(
        self,
        image: np.ndarray,
        detections: List[Tuple[np.ndarray, float, str]]
    ) -> np.ndarray:
        """
        Visualize detections on image.
        
        Args:
            image: RGB image
            detections: List of (bbox, confidence, label)
            
        Returns:
            Image with bounding boxes drawn
        """
        import cv2
        
        vis_image = image.copy()
        
        for bbox, conf, label in detections:
            x1, y1, x2, y2 = bbox.astype(int)
            
            # Draw box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            text = f"{label}: {conf:.2f}"
            cv2.putText(
                vis_image, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
        
        return vis_image
    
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
    from utils import get_frame_at_index
    
    # Initialize Grounding DINO
    dino = GroundingDINO()
    
    # Detect from text
    video_path = "assets/demo.mp4"
    frame = get_frame_at_index(video_path, 0)
    
    detections = dino.detect_from_text(frame, "the drummer")
    
    # Visualize
    vis = dino.visualize_detections(frame, detections)
    cv2.imwrite("outputs/grounding_dino_detection.jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    
    print("Detection visualization saved!")
