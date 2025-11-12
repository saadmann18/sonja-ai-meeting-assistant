#!/usr/bin/env python3
"""
Whisper-based Transcription Module
Integrates with speaker diarization for speaker-attributed transcription
"""

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import librosa
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WhisperTranscriber:
    """
    Whisper-based transcription with speaker diarization integration.
    """
    
    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        language: str = "german",
        device: Optional[str] = None
    ):
        """
        Initialize Whisper transcriber.
        
        Args:
            model_name: HuggingFace model ID
            language: Target language for transcription
            device: Device to use ('cuda' or 'cpu')
        """
        logger.info(f"Loading Whisper model: {model_name}")
        
        self.model_name = model_name
        self.language = language
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and processor
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
        
        # Set language conditioning
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=language,
            task="transcribe"
        )
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"✓ Whisper model loaded on {self.device}")
    
    def transcribe_audio(
        self,
        audio_path: str,
        return_timestamps: bool = False
    ) -> Dict:
        """
        Transcribe entire audio file.
        
        Args:
            audio_path: Path to audio file
            return_timestamps: Whether to return word-level timestamps
        
        Returns:
            Dict with transcription and metadata
        """
        start_time = time.time()
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        duration = len(audio) / 16000
        
        # Process audio
        input_features = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(self.device)
        
        # Generate transcription
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                max_length=448,
                num_beams=5,
                early_stopping=True,
                return_timestamps=return_timestamps
            )
        
        transcription = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]
        
        processing_time = (time.time() - start_time) * 1000
        
        # Count words
        word_count = len(transcription.split())
        
        return {
            'text': transcription,
            'duration': duration,
            'word_count': word_count,
            'processing_time_ms': processing_time,
            'language': self.language
        }
    
    def transcribe_segments(
        self,
        audio_path: str,
        segments: List[Dict]
    ) -> List[Dict]:
        """
        Transcribe audio segments with speaker attribution.
        
        Args:
            audio_path: Path to audio file
            segments: List of speaker segments from diarization
        
        Returns:
            List of segments with transcriptions
        """
        logger.info(f"Transcribing {len(segments)} segments...")
        
        # Load full audio
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        transcribed_segments = []
        
        for i, seg in enumerate(segments):
            # Extract segment audio
            start_sample = int(seg['start'] * 16000)
            end_sample = int(seg['end'] * 16000)
            segment_audio = audio[start_sample:end_sample]
            
            # Skip very short segments
            if len(segment_audio) < 1600:  # Less than 0.1 seconds
                transcribed_segments.append({
                    **seg,
                    'text': '',
                    'word_count': 0
                })
                continue
            
            try:
                # Process segment
                input_features = self.processor(
                    segment_audio,
                    sampling_rate=16000,
                    return_tensors="pt"
                ).input_features.to(self.device)
                
                # Generate transcription
                with torch.no_grad():
                    predicted_ids = self.model.generate(
                        input_features,
                        max_length=448,
                        num_beams=5,
                        early_stopping=True
                    )
                
                text = self.processor.batch_decode(
                    predicted_ids,
                    skip_special_tokens=True
                )[0]
                
                word_count = len(text.split())
                
                transcribed_segments.append({
                    **seg,
                    'text': text,
                    'word_count': word_count
                })
                
                if (i + 1) % 10 == 0:
                    logger.info(f"  Transcribed {i + 1}/{len(segments)} segments")
                
            except Exception as e:
                logger.error(f"Error transcribing segment {i}: {e}")
                transcribed_segments.append({
                    **seg,
                    'text': '',
                    'word_count': 0
                })
        
        logger.info(f"✓ Transcription complete")
        return transcribed_segments
    
    def detect_keywords(
        self,
        segments: List[Dict],
        keywords: List[str] = ['important', 'wichtig']
    ) -> List[Dict]:
        """
        Detect keyword mentions and extract context.
        
        Args:
            segments: Transcribed segments
            keywords: Keywords to detect
        
        Returns:
            List of keyword occurrences with context
        """
        keyword_occurrences = []
        keywords_lower = [kw.lower() for kw in keywords]
        
        for i, seg in enumerate(segments):
            text = seg.get('text', '').lower()
            
            # Check if any keyword is in the segment
            for keyword in keywords_lower:
                if keyword in text:
                    # Extract context (current segment + next 30 seconds)
                    context_segments = [seg]
                    context_text = seg.get('text', '')
                    
                    # Add following segments within 30 seconds
                    current_time = seg['end']
                    for next_seg in segments[i+1:]:
                        if next_seg['start'] - current_time <= 30:
                            context_segments.append(next_seg)
                            context_text += ' ' + next_seg.get('text', '')
                            current_time = next_seg['end']
                        else:
                            break
                    
                    keyword_occurrences.append({
                        'keyword': keyword,
                        'timestamp': seg['start'],
                        'speaker': seg['speaker'],
                        'context': context_text.strip(),
                        'segments': context_segments
                    })
        
        return keyword_occurrences
    
    def format_transcription(
        self,
        segments: List[Dict],
        keyword_occurrences: Optional[List[Dict]] = None
    ) -> str:
        """
        Format transcription with speaker labels and keyword highlighting.
        
        Args:
            segments: Transcribed segments
            keyword_occurrences: Detected keyword occurrences
        
        Returns:
            Formatted transcription text
        """
        lines = []
        
        # Create set of timestamps where keywords occur for bold formatting
        keyword_timestamps = set()
        if keyword_occurrences:
            for kw in keyword_occurrences:
                for seg in kw['segments']:
                    # Mark segments for next 2-3 sentences after keyword
                    # Approximate: 30 seconds / 3 = ~10 seconds per bold segment
                    keyword_timestamps.add(seg['start'])
        
        for seg in segments:
            text = seg.get('text', '').strip()
            if not text:
                continue
            
            speaker = seg['speaker']
            timestamp = f"{seg['start']:.2f}s"
            
            # Check if this segment should be bold (within keyword context)
            is_keyword_context = seg['start'] in keyword_timestamps
            
            if is_keyword_context:
                # Make text bold in markdown
                lines.append(f"**[{timestamp}] {speaker}: {text}**")
            else:
                lines.append(f"[{timestamp}] {speaker}: {text}")
        
        return '\n\n'.join(lines)


def demo():
    """Demo the transcription module."""
    print("\n" + "="*60)
    print("WHISPER TRANSCRIPTION DEMO")
    print("="*60)
    
    try:
        transcriber = WhisperTranscriber()
        print("\n✅ Transcriber ready!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    demo()
