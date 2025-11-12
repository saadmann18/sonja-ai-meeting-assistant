---
title: Sonja Voice Analysis
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---

# 🎙️ Sonja - Integrated Voice Analysis System

**Sonja** is an advanced voice analysis system that combines Voice Activity Detection (VAD), Speaker Diarization, and Automatic Speech Recognition (ASR) into a single, powerful pipeline. It provides speaker-attributed transcriptions with intelligent keyword detection and highlighting.

## ✨ Features

### Core Capabilities
- **🎯 Voice Activity Detection (VAD)**: Real-time speech detection with <100ms latency using Silero VAD
- **👥 Speaker Diarization**: State-of-the-art speaker identification using Pyannote.audio 3.1
- **📝 Automatic Transcription**: High-quality German transcription using OpenAI Whisper
- **🔍 Keyword Detection**: Automatic detection of important keywords ('important', 'wichtig')
- **📊 Visual Timeline**: Interactive speaker timeline visualization
- **📥 Export Options**: Download audio and transcription in multiple formats

### Advanced Features
- **Speaker Attribution**: Each transcribed segment is attributed to the correct speaker
- **Custom Speaker Names**: Rename speakers with custom labels (e.g., "Alice", "Bob")
- **Keyword Highlighting**: Text following keywords is automatically highlighted in bold
- **Context Preservation**: 30-second context windows captured for important keywords
- **Word Count Statistics**: Automatic word counting for transcriptions
- **Multi-format Support**: WAV, MP3, FLAC, OGG, M4A

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended for faster processing)
- HuggingFace account with access to Pyannote models

### Installation

1. **Clone or navigate to the Sonja directory**:
```bash
cd /path/to/Sonja
```

2. **Create and activate a conda environment**:
```bash
conda create -n voice_ai python=3.10
conda activate voice_ai
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up HuggingFace token**:
   - Visit [HuggingFace](https://huggingface.co/settings/tokens) and create an access token
   - Accept the user conditions for [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - Set the token as an environment variable:
```bash
export HF_TOKEN='your_token_here'
```

### Running the Application

```bash
python app.py
```

The application will be available at `http://localhost:7860`

## 📖 Usage Guide

### Basic Workflow

1. **Upload or Record Audio**
   - Use the "📁 Upload File" tab to upload an existing audio file
   - Or use the "🎤 Record Live" tab to record directly from your microphone

2. **Configure Settings (Optional)**
   - Set the number of speakers (0 for auto-detection)
   - Adjust VAD sensitivity threshold
   - Add custom speaker names

3. **Process Audio**
   - Click the "🚀 Process Audio" button
   - Wait for processing to complete (progress bar will show status)

4. **View Results**
   - **Summary**: Overview with statistics and word count
   - **Transcription**: Full speaker-attributed transcription with keyword highlighting
   - **Keywords**: Extracted important segments (30s context)
   - **Timeline**: Visual and text timeline of speaker segments
   - **JSON Export**: Complete results in JSON format
   - **Download**: Audio file and transcription text file

### Custom Speaker Names

To assign custom names to speakers, use the following format in the "Speaker Name Mapping" field:

```
SPEAKER_00: Alice
SPEAKER_01: Bob
SPEAKER_02: Charlie
```

The system will automatically replace default speaker labels with your custom names throughout all outputs.

### Keyword Detection

Sonja automatically detects when speakers say "important" (English) or "wichtig" (German). When detected:

1. **In Transcription Tab**: The 2-3 sentences following the keyword are displayed in **bold**
2. **In Keywords Tab**: A 30-second context window is extracted and displayed separately
3. This ensures important information is easily identifiable and preserved

## 🏗️ Architecture

### Pipeline Stages

```
Audio Input
    ↓
[1] Voice Activity Detection (VAD)
    ↓ (Speech segments)
[2] Speaker Diarization
    ↓ (Speaker-labeled segments)
[3] Transcription (Whisper)
    ↓ (Text for each segment)
[4] Keyword Detection
    ↓ (Important segments highlighted)
Output (Multi-format)
```

### Components

- **`src/vad.py`**: Silero VAD implementation for speech detection
- **`src/diarization.py`**: Pyannote.audio speaker diarization
- **`src/transcription.py`**: Whisper-based transcription with keyword detection
- **`src/pipeline.py`**: Integrated SonjaPipeline orchestrating all components
- **`src/utils.py`**: Utility functions for visualization and formatting
- **`app.py`**: Gradio web interface

## 📊 Performance

### Benchmarks
- **VAD Latency**: <100ms per second of audio
- **Diarization Error Rate (DER)**: ~19-20% on benchmark datasets
- **Transcription**: Real-time factor depends on hardware (GPU recommended)
- **Total Processing**: Varies with audio length and hardware

### Hardware Requirements
- **Minimum**: CPU with 8GB RAM (slower processing)
- **Recommended**: NVIDIA GPU with 8GB+ VRAM, 16GB RAM
- **Optimal**: NVIDIA GPU with 16GB+ VRAM, 32GB RAM

## 🔧 Configuration

### Environment Variables

```bash
# Required
export HF_TOKEN='your_huggingface_token'

# Optional
export CUDA_VISIBLE_DEVICES='0'  # Specify GPU device
```

### Model Configuration

You can customize the models used in the pipeline by modifying `app.py`:

```python
pipeline = SonjaPipeline(
    use_auth_token=HF_TOKEN,
    vad_threshold=0.5,              # VAD sensitivity (0.0-1.0)
    whisper_model="openai/whisper-small",  # Whisper model size
    language="german"                # Target language
)
```

Available Whisper models:
- `openai/whisper-tiny` (fastest, least accurate)
- `openai/whisper-base`
- `openai/whisper-small` (default, good balance)
- `openai/whisper-medium`
- `openai/whisper-large` (slowest, most accurate)

## 📥 Output Formats

### Transcription Text File

The downloadable text file includes:
- File metadata (name, date, word count)
- Speaker-attributed transcription with timestamps
- Detected keywords with context
- Clean, readable formatting

Example:
```
SONJA TRANSCRIPTION
============================================================

File: meeting.wav
Date: 2025-11-12 04:30:00
Total Word Count: 1247

============================================================

[0.50s] Alice: Guten Morgen, willkommen zur Besprechung.

[5.20s] Bob: Danke. Ich möchte etwas wichtiges besprechen.

[10.30s] Bob: Die Zahlen für das letzte Quartal sind sehr gut.

============================================================
IMPORTANT KEYWORDS
============================================================

Occurrence 1:
  Keyword: wichtig
  Timestamp: 5.20s
  Speaker: Bob
  Context: Ich möchte etwas wichtiges besprechen. Die Zahlen...
```

### JSON Export

Complete results including:
- All segments with timestamps
- Speaker statistics
- Processing times
- Metadata
- Transcriptions
- Keyword occurrences

## 🛠️ Troubleshooting

### Common Issues

**1. "Pipeline not ready" error**
- Ensure HF_TOKEN is set correctly
- Verify you've accepted the Pyannote model conditions
- Check internet connection for model downloads

**2. CUDA out of memory**
- Use a smaller Whisper model (e.g., `whisper-tiny` or `whisper-base`)
- Process shorter audio files
- Reduce batch size in transcription

**3. Poor transcription quality**
- Ensure audio is clear with minimal background noise
- Check that the correct language is set
- Try a larger Whisper model for better accuracy

**4. Speaker diarization errors**
- Specify the exact number of speakers if known
- Ensure speakers have distinct voices
- Check audio quality (clear, not overlapping speech)

### Debug Mode

To enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔄 Updates and Maintenance

This README.md file is the single source of documentation for Sonja. All updates, changes, and fixes are documented here.

### Version History

**v1.0.0** (2025-11-12)
- Initial release
- Integrated VAD + Diarization + Transcription pipeline
- Keyword detection for 'important' and 'wichtig'
- Custom speaker naming
- Multi-format export (audio + text)
- Word count statistics
- Gradio web interface

## 📄 License

This project integrates multiple open-source components:
- Silero VAD: MIT License
- Pyannote.audio: MIT License
- OpenAI Whisper: MIT License
- Gradio: Apache 2.0 License

Please refer to individual component licenses for detailed terms.

## 🙏 Acknowledgments

Sonja is built on the shoulders of giants:
- **Silero Team** for the excellent VAD model
- **Pyannote Team** for state-of-the-art speaker diarization
- **OpenAI** for the Whisper ASR model
- **Gradio Team** for the intuitive web interface framework

## 📧 Support

For issues, questions, or contributions:
1. Check the Troubleshooting section above
2. Review the configuration options
3. Ensure all dependencies are correctly installed
4. Verify HuggingFace token permissions

## 🚦 Getting Started Checklist

- [ ] Python 3.10+ installed
- [ ] Conda environment created and activated
- [ ] Dependencies installed via `pip install -r requirements.txt`
- [ ] HuggingFace account created
- [ ] Pyannote model conditions accepted
- [ ] HF_TOKEN environment variable set
- [ ] Application launched with `python app.py`
- [ ] Browser opened to `http://localhost:7860`
- [ ] Test audio uploaded or recorded
- [ ] Results reviewed in all tabs

---

**Sonja** - Making voice analysis simple, powerful, and accessible.
