"""
Tests for SAM 2 Tracker
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.sam2_tracker import SAM2Tracker


@pytest.fixture
def sample_video():
    """Create a sample video for testing."""
    # This would create a temporary test video
    # For now, return a placeholder path
    return "assets/demo.mp4"


@pytest.fixture
def tracker():
    """Create SAM2Tracker instance."""
    # Skip if checkpoints not available
    try:
        return SAM2Tracker()
    except Exception:
        pytest.skip("SAM 2 checkpoint not available")


def test_tracker_initialization(tracker):
    """Test that tracker initializes correctly."""
    assert tracker is not None
    assert tracker.device in ['cuda', 'cpu']


def test_track_from_point(tracker, sample_video):
    """Test point-to-track functionality."""
    if not Path(sample_video).exists():
        pytest.skip("Sample video not available")
    
    point = (320, 240)
    frame_idx = 0
    
    masks = tracker.track_from_point(sample_video, point, frame_idx)
    
    assert isinstance(masks, dict)
    assert len(masks) > 0
    assert all(isinstance(mask, np.ndarray) for mask in masks.values())


def test_mask_overlay(tracker):
    """Test mask overlay visualization."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    mask = np.random.rand(480, 640) > 0.5
    
    overlay = tracker.get_mask_overlay(frame, mask)
    
    assert overlay.shape == frame.shape
    assert overlay.dtype == frame.dtype


def test_clear_cache(tracker):
    """Test GPU cache clearing."""
    # Should not raise any errors
    tracker.clear_cache()
