"""
Sonja - Integrated Voice Analysis System
Production-ready pipeline for VAD, speaker diarization, and transcription
"""

from .vad import SileroVAD
from .diarization import SpeakerDiarization
from .pipeline import SonjaPipeline
from .transcription import WhisperTranscriber
from . import utils

__version__ = "1.0.0"
__all__ = [
    'SileroVAD',
    'SpeakerDiarization',
    'SonjaPipeline',
    'WhisperTranscriber',
    'utils'
]
