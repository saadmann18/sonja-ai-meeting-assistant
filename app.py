#!/usr/bin/env python3
"""
Sonja - Integrated Voice Analysis System
VAD + Speaker Diarization + Transcription with Keyword Detection
"""

import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import json
import os
import tempfile
import soundfile as sf
from typing import Optional, Tuple, List, Dict
from datetime import datetime

from src.pipeline import SonjaPipeline
from src.utils import visualize_timeline, segment_to_rttm


# Initialize pipeline
print("Initializing Sonja pipeline...")
HF_TOKEN = os.environ.get('HF_TOKEN', None)

if not HF_TOKEN:
    print("⚠️  No HF_TOKEN found. Set it with: export HF_TOKEN='your_token_here'")
    print("Pipeline will work with VAD only until token is provided.")

try:
    pipeline = SonjaPipeline(
        use_auth_token=HF_TOKEN,
        vad_threshold=0.5,
        whisper_model="openai/whisper-small",
        language="german"
    )
    PIPELINE_READY = True
except Exception as e:
    print(f"⚠️  Could not initialize full pipeline: {e}")
    print("Will use limited mode")
    PIPELINE_READY = False


def apply_speaker_names(segments: List[Dict], speaker_mapping: Dict[str, str]) -> List[Dict]:
    """Apply custom speaker names to segments."""
    if not speaker_mapping:
        return segments
    
    renamed_segments = []
    for seg in segments:
        new_seg = seg.copy()
        if seg['speaker'] in speaker_mapping and speaker_mapping[seg['speaker']]:
            new_seg['speaker'] = speaker_mapping[seg['speaker']]
        renamed_segments.append(new_seg)
    return renamed_segments


def create_timeline_plot(segments: List[Dict], duration: float) -> plt.Figure:
    """Create a visual timeline plot of speaker segments."""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Get unique speakers and assign colors
    speakers = sorted(set(seg['speaker'] for seg in segments))
    colors = plt.cm.Set3(np.linspace(0, 1, len(speakers)))
    speaker_colors = {speaker: colors[i] for i, speaker in enumerate(speakers)}
    
    # Plot segments
    for seg in segments:
        color = speaker_colors[seg['speaker']]
        ax.barh(
            0,
            seg['duration'],
            left=seg['start'],
            height=0.8,
            color=color,
            edgecolor='black',
            linewidth=0.5
        )
        
        # Add speaker label in the middle of long segments
        if seg['duration'] > 1.0:
            mid = seg['start'] + seg['duration'] / 2
            ax.text(
                mid, 0, seg['speaker'],
                ha='center', va='center',
                fontsize=8, fontweight='bold'
            )
    
    # Formatting
    ax.set_xlim(0, duration)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_yticks([])
    ax.set_title('Speaker Timeline', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    # Legend
    legend_patches = [
        mpatches.Patch(color=speaker_colors[speaker], label=speaker)
        for speaker in speakers
    ]
    ax.legend(handles=legend_patches, loc='upper right')
    
    plt.tight_layout()
    return fig


def format_transcription_with_keywords(segments: List[Dict], keyword_occurrences: List[Dict]) -> str:
    """Format transcription with keyword highlighting."""
    lines = []
    
    # Create set of segment starts that are in keyword contexts
    keyword_segment_starts = set()
    if keyword_occurrences:
        for kw in keyword_occurrences:
            for seg in kw['segments']:
                keyword_segment_starts.add(seg['start'])
    
    for seg in segments:
        text = seg.get('text', '').strip()
        if not text:
            continue
        
        speaker = seg['speaker']
        timestamp = f"{seg['start']:.2f}s"
        
        # Check if this segment is in a keyword context
        is_keyword_context = seg['start'] in keyword_segment_starts
        
        if is_keyword_context:
            # Make text bold
            lines.append(f"**[{timestamp}] {speaker}: {text}**")
        else:
            lines.append(f"[{timestamp}] {speaker}: {text}")
    
    return '\n\n'.join(lines)


def process_audio(
    audio_file,
    audio_record,
    num_speakers: Optional[int] = None,
    vad_threshold: float = 0.5,
    speaker_names: str = "",
    progress=gr.Progress()
) -> Tuple[str, str, str, str, plt.Figure, str, str, str]:
    """
    Process audio file through the Sonja pipeline.
    
    Returns:
        Tuple of (summary, transcription, keywords, timeline, plot, json, audio_download, txt_download)
    """
    # Use recorded audio if available, otherwise use uploaded file
    audio_source = audio_record if audio_record is not None else audio_file
    
    if audio_source is None:
        return "Please upload an audio file or record using the microphone", "", "", "", None, "", None, None
    
    if not PIPELINE_READY:
        return "Pipeline not ready. Please set HF_TOKEN environment variable.", "", "", "", None, "", None, None
    
    try:
        progress(0.1, desc="Loading audio...")
        
        # Update VAD threshold if changed
        pipeline.vad.threshold = vad_threshold
        
        progress(0.3, desc="Running VAD and Diarization...")
        
        # Process file
        num_speakers_param = int(num_speakers) if num_speakers and num_speakers > 0 else None
        
        result = pipeline.process_file(
            audio_source,
            num_speakers=num_speakers_param,
            return_vad=True,
            return_stats=True
        )
        
        progress(0.8, desc="Generating outputs...")
        
        # Parse speaker names
        speaker_mapping = {}
        if speaker_names.strip():
            lines = [line.strip() for line in speaker_names.strip().split('\n') if line.strip()]
            for line in lines:
                if ':' in line:
                    parts = line.split(':', 1)
                    speaker_id = parts[0].strip()
                    custom_name = parts[1].strip()
                    if custom_name:
                        speaker_mapping[speaker_id] = custom_name
        
        # Apply custom speaker names
        if speaker_mapping:
            result['speaker_segments'] = apply_speaker_names(result['speaker_segments'], speaker_mapping)
            result['transcribed_segments'] = apply_speaker_names(result['transcribed_segments'], speaker_mapping)
            
            # Update keyword occurrences with new names
            for kw in result['keyword_occurrences']:
                if kw['speaker'] in speaker_mapping:
                    kw['speaker'] = speaker_mapping[kw['speaker']]
                for seg in kw['segments']:
                    if seg['speaker'] in speaker_mapping:
                        seg['speaker'] = speaker_mapping[seg['speaker']]
            
            # Update speaker statistics with new names
            if 'speaker_statistics' in result:
                new_stats = {}
                for speaker, stats in result['speaker_statistics'].items():
                    new_name = speaker_mapping.get(speaker, speaker)
                    new_stats[new_name] = stats
                result['speaker_statistics'] = new_stats
        
        # Create summary
        summary_lines = []
        summary_lines.append("# Processing Results\n")
        
        # Determine source type for display
        source_type = "Recorded Audio" if audio_record is not None else "Uploaded File"
        file_name = Path(audio_source).name if audio_source else "Unknown"
        summary_lines.append(f"**Source:** {source_type}\n")
        summary_lines.append(f"**File:** {file_name}\n")
        summary_lines.append(f"**Speakers Detected:** {result['metadata']['num_speakers']}")
        summary_lines.append(f"**Speaker Segments:** {result['metadata']['num_segments']}")
        summary_lines.append(f"**Total Speech Time:** {result['metadata']['total_speech_time']:.2f}s")
        summary_lines.append(f"**Total Word Count:** {result['metadata']['total_word_count']}\n")
        
        summary_lines.append("## Processing Time")
        summary_lines.append(f"- VAD: {result['processing_time']['vad_ms']:.2f}ms")
        summary_lines.append(f"- Diarization: {result['processing_time']['diarization_ms']:.2f}ms")
        summary_lines.append(f"- Transcription: {result['processing_time']['transcription_ms']:.2f}ms")
        summary_lines.append(f"- **Total: {result['processing_time']['total_ms']:.2f}ms**\n")
        
        # Speaker statistics
        if 'speaker_statistics' in result:
            summary_lines.append("## Speaker Statistics\n")
            for speaker, stats in result['speaker_statistics'].items():
                summary_lines.append(f"### {speaker}")
                summary_lines.append(f"- Total speaking time: {stats['total_time']:.2f}s")
                summary_lines.append(f"- Number of segments: {stats['num_segments']}")
                summary_lines.append(f"- Average segment duration: {stats['avg_segment_duration']:.2f}s\n")
        
        summary_text = "\n".join(summary_lines)
        
        # Create transcription with keyword highlighting
        transcription_text = format_transcription_with_keywords(
            result['transcribed_segments'],
            result['keyword_occurrences']
        )
        
        # Create keywords tab content
        keywords_lines = ["# Important Keywords Detected\n"]
        if result['keyword_occurrences']:
            for i, kw in enumerate(result['keyword_occurrences'], 1):
                keywords_lines.append(f"## Occurrence {i}")
                keywords_lines.append(f"**Keyword:** {kw['keyword']}")
                keywords_lines.append(f"**Timestamp:** {kw['timestamp']:.2f}s")
                keywords_lines.append(f"**Speaker:** {kw['speaker']}")
                keywords_lines.append(f"**Context (30s):**")
                keywords_lines.append(f"{kw['context']}\n")
                keywords_lines.append("---\n")
        else:
            keywords_lines.append("No keywords ('important' or 'wichtig') detected in the transcription.")
        
        keywords_text = "\n".join(keywords_lines)
        
        # Create timeline text
        timeline_lines = ["# Speaker Timeline\n"]
        timeline_lines.append("```")
        for seg in result['speaker_segments']:
            timeline_lines.append(
                f"{seg['start']:7.2f}s - {seg['end']:7.2f}s: {seg['speaker']} ({seg['duration']:.2f}s)"
            )
        timeline_lines.append("```")
        timeline_text = "\n".join(timeline_lines)
        
        # JSON output
        json_output = json.dumps(result, indent=2, default=str)
        
        # Create plot
        duration = max(seg['end'] for seg in result['speaker_segments'])
        plot = create_timeline_plot(result['speaker_segments'], duration)
        
        # Save transcription to text file for download
        txt_path = audio_source.replace(Path(audio_source).suffix, '_transcription.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("SONJA TRANSCRIPTION\n")
            f.write("="*60 + "\n\n")
            f.write(f"File: {file_name}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Word Count: {result['metadata']['total_word_count']}\n\n")
            f.write("="*60 + "\n\n")
            
            # Write transcription
            for seg in result['transcribed_segments']:
                text = seg.get('text', '').strip()
                if text:
                    f.write(f"[{seg['start']:.2f}s] {seg['speaker']}: {text}\n\n")
            
            # Write keywords section
            if result['keyword_occurrences']:
                f.write("\n" + "="*60 + "\n")
                f.write("IMPORTANT KEYWORDS\n")
                f.write("="*60 + "\n\n")
                for i, kw in enumerate(result['keyword_occurrences'], 1):
                    f.write(f"Occurrence {i}:\n")
                    f.write(f"  Keyword: {kw['keyword']}\n")
                    f.write(f"  Timestamp: {kw['timestamp']:.2f}s\n")
                    f.write(f"  Speaker: {kw['speaker']}\n")
                    f.write(f"  Context: {kw['context']}\n\n")
        
        progress(1.0, desc="Complete!")
        
        return summary_text, transcription_text, keywords_text, timeline_text, plot, json_output, audio_source, txt_path
        
    except Exception as e:
        error_msg = f"Error processing audio: {str(e)}\n\n"
        error_msg += "Make sure you have:\n"
        error_msg += "1. Valid HF_TOKEN environment variable\n"
        error_msg += "2. Accepted model conditions at https://huggingface.co/pyannote/speaker-diarization-3.1"
        return error_msg, "", "", "", None, "", None, None


def create_demo():
    """Create Gradio interface."""
    
    with gr.Blocks(title="Sonja - Voice Analysis System", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎙️ Sonja - Integrated Voice Analysis System
        
        Upload or record audio to get:
        - **Voice Activity Detection (VAD)** with <100ms latency
        - **Speaker Diarization** with state-of-the-art accuracy
        - **Automatic Transcription** with speaker attribution
        - **Keyword Detection** for important information
        
        **Supported formats:** WAV, MP3, FLAC, OGG, M4A
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Input")
                
                with gr.Tabs() as input_tabs:
                    with gr.Tab("📁 Upload File"):
                        audio_input = gr.Audio(
                            label="Upload Audio File",
                            type="filepath",
                            sources=["upload"]
                        )
                    
                    with gr.Tab("🎤 Record Live"):
                        audio_record = gr.Audio(
                            label="Record Audio",
                            type="filepath",
                            sources=["microphone"]
                        )
                        gr.Markdown("""
                        **Tips for recording:**
                        - Click the microphone icon to start
                        - Speak clearly
                        - Click stop when finished
                        - Click "🚀 Process Audio" below
                        """)
                
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    num_speakers = gr.Number(
                        label="Number of Speakers (0 for auto-detection)",
                        value=0,
                        precision=0,
                        minimum=0,
                        maximum=10,
                        info="Set to 0 for automatic speaker detection"
                    )
                    
                    vad_threshold = gr.Slider(
                        label="VAD Sensitivity Threshold",
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        info="Lower = more sensitive to speech"
                    )
                    
                    gr.Markdown("### 👥 Custom Speaker Names")
                    gr.Markdown("""
                    Enter custom names for speakers (one per line):
                    
                    Format: `SPEAKER_00: John Doe`
                    
                    Example:
                    ```
                    SPEAKER_00: Alice
                    SPEAKER_01: Bob
                    ```
                    """)
                    
                    speaker_names = gr.Textbox(
                        label="Speaker Name Mapping",
                        placeholder="SPEAKER_00: Alice\nSPEAKER_01: Bob",
                        lines=5,
                        info="Leave empty to use default speaker labels"
                    )
                
                process_btn = gr.Button("🚀 Process Audio", variant="primary", size="lg")
                
                gr.Markdown("""
                ### Tips:
                - For best results, use clear audio with minimal background noise
                - Specify number of speakers if known for better accuracy
                - Keywords 'important' and 'wichtig' are automatically detected
                """)
            
            with gr.Column(scale=2):
                gr.Markdown("## Results")
                
                with gr.Tabs():
                    with gr.Tab("Summary"):
                        summary_output = gr.Markdown(label="Summary")
                    
                    with gr.Tab("Transcription"):
                        transcription_output = gr.Markdown(label="Full Transcription")
                        gr.Markdown("""
                        **Note:** Text in **bold** appears after keywords ('important'/'wichtig')
                        """)
                    
                    with gr.Tab("Keywords"):
                        keywords_output = gr.Markdown(label="Important Keywords")
                    
                    with gr.Tab("Timeline"):
                        timeline_plot = gr.Plot(label="Visual Timeline")
                        timeline_output = gr.Markdown(label="Timeline Details")
                    
                    with gr.Tab("JSON Export"):
                        json_output = gr.Code(
                            label="Full Results (JSON)",
                            language="json",
                            lines=20
                        )
                    
                    with gr.Tab("📥 Download"):
                        gr.Markdown("### Download Files")
                        download_audio = gr.File(
                            label="Download Audio File",
                            interactive=False
                        )
                        download_txt = gr.File(
                            label="Download Transcription (TXT)",
                            interactive=False
                        )
                        gr.Markdown("""
                        Download the original audio and transcription text file.
                        The text file includes speaker-attributed transcription and detected keywords.
                        """)
        
        # Event handler for process button
        process_btn.click(
            fn=process_audio,
            inputs=[audio_input, audio_record, num_speakers, vad_threshold, speaker_names],
            outputs=[
                summary_output,
                transcription_output,
                keywords_output,
                timeline_output,
                timeline_plot,
                json_output,
                download_audio,
                download_txt
            ]
        )
        
        # Footer
        gr.Markdown("""
        ---
        **Sonja** - Integrated Voice Analysis System
        
        **Tech Stack:** Silero VAD + Pyannote.audio 3.1 + Whisper | **GPU:** CUDA supported
        
        **Note:** First run may take longer due to model downloads
        """)
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    
    # Launch settings
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
