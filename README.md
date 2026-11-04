# 🎬 video-clipper

> **An open-source, fully local AI pipeline and web studio that turns long-form videos into viral vertical shorts for TikTok, Instagram Reels, and YouTube Shorts.**
> A modular, transparent, and tunable alternative to SaaS platforms like Vizard AI and Opus Clip.

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Streamlit](https://img.shields.io/badge/UI-Clipper%20Studio-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ⚡ Highlights

- **🔒 100% Local & Privacy-First**: Run entirely on your own hardware — zero subscription fees, no cloud API limits, no external video uploads.
- **🧠 Multimodal Signal Extraction**:
  - **Audio Excitement**: Volume (RMS) and fundamental frequency / pitch tracking (`librosa.pyin`).
  - **Semantic Novelty**: Sentence embeddings (`all-MiniLM-L6-v2`) and contextual surprise scoring.
  - **Hinglish & Multilingual NLP**: Heuristic detection of questions, punchlines, emotional hooks, and slang.
  - **Viral Hook Detector**: Tiny causal Hook-LLM (`Qwen/Qwen2.5-1.5B-Instruct`) evaluating 3-second hook potential.
  - **Visual Dynamics**: MediaPipe / OpenCV face detection, facial movement, and scene-change optical flow.
- **🎯 Genre & Platform Tunable**:
  - Over **16 built-in genre profiles** (Podcast, Interview, Stand-up Comedy, Gaming, Tech Reviews, Education, etc.).
  - **Platform-specific constraints**: Optimized duration caps, silence penalties, and cadence adjustments for **TikTok**, **Instagram Reels**, and **YouTube Shorts**.
  - Non-Maximum Suppression (Temporal NMS) to eliminate overlapping cuts.
- **🎨 Shorts-Ready Video Rendering**:
  - Automatic **9:16 vertical** (1080×1920 or 720×1280), **4:5**, or **1:1 square** canvas formatting.
  - **Blurred background layout** or **smart crop-to-fill** with customizable horizontal focus.
  - Word-wrapped, synchronized **burned-in subtitles** (ASS styling with custom font, size, outline, color, and positioning).
  - Target audio normalization to **-16 LUFS**.
  - Hardware acceleration with **NVIDIA NVENC (`h264_nvenc`)** and CPU fallback (`libx264`).
- **🖥️ Clipper Studio Web UI**: Modern Streamlit frontend for visual timeline inspection, interactive score tuning, clip trimming, and one-click batch rendering with ZIP exports.
- **🐳 Dockerized**: Production-grade Dockerfile and Docker Compose configurations supporting both CPU and NVIDIA GPU acceleration.

---

## 🏗️ Architecture

```text
               Long-Form Video (YouTube URL or Local File)
                                  │
                                  ▼
                     [ video_ingestion.py ]
                     (yt-dlp + FFmpeg extraction)
                      ├── 16 kHz Mono WAV Audio
                      └── Keyframes (1 fps)
                                  │
      ┌───────────────────────────┼───────────────────────────┐
      ▼                           ▼                           ▼
[ audio_transcription.py ]   [ audio_analysis.py ]   [ visual_analysis.py ]
 (faster-whisper large-v3)       (librosa RMS           (MediaPipe Face +
  Word-level timestamps           & pyin pitch)           Optical Flow)
      │
      ├───────────────────────────┐
      ▼                           ▼
[ text_analysis.py ]     [ hook_detector.py ]
(all-MiniLM embeddings   (Qwen2.5-1.5B-Instruct
 + Hinglish heuristics)   3-second hook scoring)
      │                           │
      └───────────────────────────┼───────────────────────────┘
                                  │
                                  ▼
                       [ Smart Windowing Fusion ]
                      (run_pipeline.py / clip_engine.py)
                                  │
                                  ▼
                           [ signals.csv ]
                                  │
                                  ▼
                        [ rank_clips.py ]
                 ├── Genre Weights (weights.json)
                 ├── Platform Profiles (TikTok/Reels/Shorts)
                 └── Temporal Non-Maximum Suppression (NMS)
                                  │
                                  ▼
                     [ suggested_clips.json ]
                                  │
                                  ▼
                       [ video_renderer.py ]
                 ├── 9:16 Canvas & Background Blur
                 ├── Burned-in Subtitles (ASS)
                 ├── Audio Normalization (-16 LUFS)
                 └── NVENC / libx264 Encoding
                                  │
                                  ▼
                       Production-Ready Shorts!
```

---

## 🚀 Quick Start with Docker

The fastest way to get started is using Docker Compose.

### 1. Web UI (Clipper Studio)

Launch the full interactive studio on port **8503**:

```bash
docker compose up -d ui
```

Open your browser to:
👉 **[http://localhost:8503](http://localhost:8503)**

### 2. CLI Batch Processing

Process a YouTube video directly through the command line inside Docker:

```bash
VIDEO_URL="https://www.youtube.com/watch?v=YOUR_VIDEO_ID" docker compose run --rm clipper
```

Rendered shorts will be written to `./pipeline_data/shorts/`.

### 3. GPU Acceleration (NVIDIA)

To leverage an NVIDIA GPU for both transcription, Hook-LLM inference, and NVENC video rendering:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ui
```

---

## 💻 Local Setup (Without Docker)

### System Prerequisites

1. **Python 3.10 or 3.11**
2. **FFmpeg** installed system-wide:
   - **Ubuntu/Debian**:
     ```bash
     sudo apt update && sudo apt install -y ffmpeg libsndfile1 fontconfig fonts-noto-core
     ```
   - **Fedora/RHEL**:
     ```bash
     sudo dnf install -y ffmpeg libsndfile fontconfig google-noto-sans-fonts
     ```
   - **macOS (Homebrew)**:
     ```bash
     brew install ffmpeg libsndfile
     ```
   - **Windows**: Install FFmpeg via `winget install Gyan.FFmpeg` or download from [ffmpeg.org](https://ffmpeg.org).

### Installation

```bash
# Clone the repository
git clone https://github.com/kirat11X/video--clipper-vizard-AI-replica-automatic-short-form-clip-generator-.git
cd video--clipper-vizard-AI-replica-automatic-short-form-clip-generator-

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install PyTorch
# For NVIDIA GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu121
# For CPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Using Clipper Studio (Web UI)

Start the local Streamlit dashboard:

```bash
streamlit run app.py
```

### Studio Workflow:
1. **Source & Ingest**: Paste a YouTube link or upload a local video file (`.mp4`, `.mov`, `.mkv`). Configure Whisper model size (`large-v3`, `medium`, `base`), language, and quality height cap.
2. **Interactive Signals**: Inspect the multimodal timeline: audio excitation, speaker pitch, facial presence, visual movement, and semantic novelty. Search through the word-level transcript.
3. **Score & Fine-Tune**:
   - Choose from 16+ genre presets (Podcast, Comedy, Gaming, etc.) or create your own custom weight preset.
   - Select target platform profile (**TikTok**, **Instagram Reels**, or **YouTube Shorts**).
   - Adjust duration bounds, minimum spacing, and overlap thresholds.
   - Manually trim, rename, add, or exclude candidate clips.
4. **Style & Render**:
   - Canvas format: `1080×1920` (9:16 vertical), `720×1280`, `1080×1350` (4:5), or `1080×1080` (1:1).
   - Layout: Crop-to-fill with horizontal focal slider or blurred background.
   - Captions: Customize font (`Noto Sans`, `Montserrat`, etc.), size, bolding, colors, and margins.
   - Audio normalization: Automatic loudness leveling to -16 LUFS.
   - Instant preview, single-clip render, or batch export to ZIP.

---

## ⌨️ Command Line Usage

Run the end-to-end pipeline headlessly from the terminal:

```bash
python run_pipeline.py \
  --url "https://www.youtube.com/watch?v=EXAMPLE" \
  --genre podcast \
  --platform shorts \
  --workspace pipeline_data
```

### CLI Arguments:
- `--url`: YouTube URL or path to source video.
- `--genre`: Preset genre (`podcast`, `interview`, `comedy`, `gaming`, `educational`, `tech_reviews`, etc., or `auto`).
- `--platform`: Target format profile (`shorts`, `reels`, `tiktok`).
- `--workspace`: Directory for intermediate artifacts and final outputs (default: `pipeline_data`).

---

## 📁 Repository Structure

```text
├── app.py                     # Clipper Studio Streamlit Web UI
├── clip_engine.py             # UI backend logic, workspace manager & scoring core
├── job_runner.py              # Asynchronous background job runner with progress tracking
├── run_pipeline.py            # CLI pipeline orchestrator and smart window generator
├── video_ingestion.py         # Video download (yt-dlp) and audio/frame extraction
├── audio_transcription.py     # Speech-to-text with faster-whisper & cuDNN safety probe
├── audio_analysis.py          # Librosa volume (RMS) & pitch (pyin) feature extraction
├── audio_validator.py         # Audio signal normalization and sanity checks
├── text_analysis.py           # MiniLM sentence embeddings & Hinglish heuristic scoring
├── hook_detector.py           # Tiny Qwen2.5-1.5B causal LLM 3-second hook scoring
├── visual_analysis.py         # Face presence (MediaPipe/Haar) & optical flow motion
├── clip_selector.py           # Rule-based candidate selection & duration guards
├── rank_clips.py              # Platform profiles, genre weights & Temporal NMS ranking
├── video_renderer.py          # Vertical canvas framing, ASS captions & NVENC rendering
├── weights.json               # Configurable genre signal weights & platform cutoffs
├── evaluate_pipeline.py       # Metrics and benchmark evaluation utilities
├── Dockerfile                 # Container image specification (Python 3.11 + FFmpeg)
├── docker-compose.yml         # Compose configuration for Clipper Studio UI and CLI
├── docker-compose.gpu.yml     # Compose override for NVIDIA GPU acceleration
├── requirements.txt           # Python dependencies
└── README.md                  # System documentation
```

---

## 📊 Comparison: video-clipper vs. Commercial SaaS

| Feature | video-clipper | Vizard AI / Opus Clip |
| :--- | :---: | :---: |
| **Hosting** | **100% Local / Self-Hosted** | Cloud SaaS |
| **Subscription Cost** | **Free & Open Source** | \$15 - \$50+ / month |
| **Data Privacy** | **Complete (Zero data leaks)** | Uploaded to third-party cloud |
| **Scoring Explainability** | **Full visibility into signal weights** | Closed black-box |
| **Custom Presets** | **Editable JSON weights & presets** | Locked presets |
| **Hinglish / Multilingual** | **Built-in slang & question hooks** | Limited / English-centric |
| **Hardware Acceleration** | **NVIDIA NVENC / CPU fallback** | Proprietary cloud GPUs |
| **Export Formats** | **9:16, 4:5, 1:1, full control** | Fixed aspect ratios |

---

## 🛠️ Configuration & Customization

### Signal Weights (`weights.json`)

Each genre applies a tuned weight vector across 10 normalized signals:
1. `audio_excitation`: Loudness and pitch dynamics.
2. `speech_rate_change`: Tempo variation across speech windows.
3. `silence_breaks`: Silence percentage (penalized with negative weights).
4. `semantic_novelty`: Information content relative to surrounding context.
5. `sentiment_intensity`: Emotional polarity of spoken words.
6. `hook_phrase_score`: Question markers and viral phrasing patterns.
7. `face_presence`: Ratio of frames with visible speaker faces.
8. `face_motion`: Speaker motion during speaking segments.
9. `scene_change_rate`: Camera cuts and visual pacing.
10. `laughter_or_reaction`: Audience reaction / laugh markers.

You can modify existing genres or add custom profiles directly in `weights.json` or save them interactively through Clipper Studio.

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).

---

## ⚠️ Disclaimer

*video-clipper is an independent, educational open-source implementation inspired by modern AI clipping workflows. It is not affiliated with, endorsed by, or sponsored by Vizard AI, Opus Clip, or any commercial entity.*
