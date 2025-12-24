"""Utility modules for VTrackAI."""

from .video_utils import (
    validate_video,
    extract_frames,
    get_frame_at_index,
    get_video_info,
    create_video_from_frames,
    generate_thumbnail,
    resize_video
)

from .audio_utils import (
    extract_audio_from_video,
    merge_audio_with_video,
    load_audio,
    save_audio,
    convert_audio_format,
    normalize_audio,
    get_audio_duration,
    generate_waveform_image,
    mix_audio_tracks
)

__all__ = [
    # Video utilities
    'validate_video',
    'extract_frames',
    'get_frame_at_index',
    'get_video_info',
    'create_video_from_frames',
    'generate_thumbnail',
    'resize_video',
    # Audio utilities
    'extract_audio_from_video',
    'merge_audio_with_video',
    'load_audio',
    'save_audio',
    'convert_audio_format',
    'normalize_audio',
    'get_audio_duration',
    'generate_waveform_image',
    'mix_audio_tracks',
]
