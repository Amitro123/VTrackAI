"""
Tests for video utilities
"""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.video_utils import (
    validate_video,
    get_video_info,
    create_video_from_frames
)


def test_validate_video_nonexistent():
    """Test validation of non-existent video."""
    is_valid, msg = validate_video("nonexistent.mp4")
    assert not is_valid
    assert "not found" in msg.lower()


def test_validate_video_invalid_format():
    """Test validation of invalid format."""
    # Create a temporary text file
    temp_file = Path("temp_test.txt")
    temp_file.write_text("test")
    
    try:
        is_valid, msg = validate_video(str(temp_file))
        assert not is_valid
        assert "format" in msg.lower()
    finally:
        temp_file.unlink(missing_ok=True)


def test_create_video_from_frames():
    """Test video creation from frames."""
    # Create dummy frames
    frames = [
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for _ in range(10)
    ]
    
    output_path = "temp_test_video.mp4"
    
    try:
        success = create_video_from_frames(frames, output_path, fps=30.0)
        assert success
        assert Path(output_path).exists()
    finally:
        Path(output_path).unlink(missing_ok=True)


def test_create_video_empty_frames():
    """Test video creation with empty frames list."""
    success = create_video_from_frames([], "output.mp4")
    assert not success
