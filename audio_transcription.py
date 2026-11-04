import json
from pathlib import Path
import os
import sys
from typing import Iterable
import ctypes
import ctypes.util


def _cudnn_available() -> bool:
    """Best-effort check that cuDNN shared libs are available for CUDA inference.

    Some GPU backends (e.g., CTranslate2) may abort the process if cuDNN cannot be
    loaded at runtime. We probe for the presence of cuDNN libraries up-front so we
    can fall back to CPU instead of crashing.
    """
    candidates = []

    # The crash you hit is specifically about libcudnn_ops.* not being loadable.
    # Require that library (not just libcudnn.so) to be present.
    for name in ("cudnn_ops",):
        lib = ctypes.util.find_library(name)
        if lib:
            candidates.append(lib)

    # Add common SONAMEs as fallbacks.
    candidates.extend([
        "libcudnn_ops.so.9.1.0",
        "libcudnn_ops.so.9.1",
        "libcudnn_ops.so.9",
        "libcudnn_ops.so",
    ])

    seen = set()
    for lib in candidates:
        if lib in seen:
            continue
        seen.add(lib)
        try:
            ctypes.CDLL(lib)
            return True
        except Exception:
            continue

    return False


def _iter_nvidia_package_lib_dirs() -> Iterable[str]:
    """Yield candidate directories that contain NVIDIA-provided shared libraries.

    When installed via pip, NVIDIA CUDA/cuDNN wheels place .so files under
    site-packages/nvidia/*/lib. Those paths are not always on the dynamic loader
    search path, which can cause hard aborts when GPU backends dlopen cuDNN.
    """
    try:
        import nvidia  # type: ignore

        # nvidia is a namespace package (no __file__), so walk __path__ instead.
        # Typical layout: site-packages/nvidia/<component>/lib
        for nvidia_root in list(nvidia.__path__):
            for entry in os.listdir(nvidia_root):
                lib_dir = os.path.join(nvidia_root, entry, "lib")
                if os.path.isdir(lib_dir):
                    yield lib_dir
    except Exception:
        return


def _prepend_to_ld_library_path(paths: Iterable[str]) -> None:
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    existing_parts = [p for p in existing.split(":") if p]

    new_parts = []
    seen = set(existing_parts)
    for p in paths:
        if p and p not in seen:
            new_parts.append(p)
            seen.add(p)

    if new_parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join(new_parts + existing_parts)


def _configure_cuda_runtime() -> None:
    """Best-effort CUDA runtime configuration for faster-whisper GPU mode."""
    _prepend_to_ld_library_path(_iter_nvidia_package_lib_dirs())

    # Preload cuDNN libraries (absolute paths) to avoid dlopen search path issues.
    try:
        import nvidia.cudnn  # type: ignore

        cudnn_root = list(nvidia.cudnn.__path__)[0]
        cudnn_lib_dir = os.path.join(cudnn_root, "lib")
        if os.path.isdir(cudnn_lib_dir):
            # Load the major-versioned shared libs first for best compatibility.
            names = sorted(
                (f for f in os.listdir(cudnn_lib_dir) if f.startswith("libcudnn") and ".so" in f),
                key=lambda s: (0 if s.endswith(".so.9") else 1, s),
            )
            for fname in names:
                candidate = os.path.join(cudnn_lib_dir, fname)
                try:
                    ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    continue
    except Exception:
        pass

    # CTranslate2 dlopens libcublas.so.12 by name; LD_LIBRARY_PATH edits made after
    # process start are ignored by the loader, so preload it by absolute path too.
    try:
        import nvidia.cublas  # type: ignore

        cublas_lib_dir = os.path.join(list(nvidia.cublas.__path__)[0], "lib")
        for fname in sorted(os.listdir(cublas_lib_dir)):
            if fname.startswith("libcublas") and fname.endswith(".so.12"):
                try:
                    ctypes.CDLL(os.path.join(cublas_lib_dir, fname), mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    continue
    except Exception:
        pass

class AudioTranscriber:
    def __init__(self, model_size="small", device="cpu", compute_type="int8"):
        """
        Initializes the Whisper model with memory-safe defaults.
        
        Args:
            model_size (str): 'tiny', 'base', 'small', 'medium', 'large-v3'.
                              'small' is the recommended balanced default.
            device (str): 'cuda' if you have an NVIDIA GPU, else 'cpu'.
            compute_type (str): 'float16' for GPU, 'int8' for CPU.
        """
        self.device = device
        if device == "cuda":
            _configure_cuda_runtime()

        cpu_threads = min(4, os.cpu_count() or 4) if device == "cpu" else 0
        print(f"🧠 Loading Whisper model: {model_size} on {device} (cpu_threads: {cpu_threads or 'default'})...")
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                num_workers=1,
            )
            print("✅ Model loaded successfully.")
        except Exception as e:
            if model_size not in ("base", "small") and device == "cpu":
                print(f"⚠️ Failed to load {model_size} ({e}). Falling back to 'small' for memory safety...")
                model_size = "small"
                self.model = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                    num_workers=1,
                )
                print("✅ Fallback model 'small' loaded successfully.")
            else:
                print(f"❌ Error loading model: {e}")
                raise

    def transcribe(self, audio_path, language=None, beam_size=5):
        """
        Transcribes audio and extracts word-level timestamps with VAD filtering.
        
        Args:
            audio_path (str): Path to the .wav file.
            
        Returns:
            dict: Structured data containing full text and word segments.
        """
        import gc
        effective_beam = min(beam_size, 2) if self.device == "cpu" else beam_size
        print(f"🎙️  Transcribing audio: {audio_path} (beam_size={effective_beam}, vad_filter=True)...")
        
        # Run transcription with word_timestamps=True and vad_filter=True
        segments, info = self.model.transcribe(
            str(audio_path), 
            word_timestamps=True,
            beam_size=effective_beam,
            vad_filter=True,
            language=language or None,  # None = auto-detect
        )

        full_transcript = []
        words_data = []

        print(f"   Detected language: {info.language} (Probability: {info.language_probability:.2f})")

        for i, segment in enumerate(segments):
            full_transcript.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })
            
            if segment.words:
                for word in segment.words:
                    words_data.append({
                        "word": word.word.strip(),
                        "start": word.start,
                        "end": word.end,
                        "score": word.probability
                    })

            if i % 25 == 0:
                pct = (segment.end / max(1.0, info.duration)) * 100.0
                print(f"   ⏳ Transcribed {segment.end:.1f}s / {info.duration:.1f}s ({pct:.1f}%)", flush=True)

            if i % 100 == 0:
                gc.collect()

        result = {
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": full_transcript,
            "words": words_data
        }
        
        print(f"✅ Transcription complete! Processed {len(words_data)} words.")
        return result

    def save_to_json(self, data, output_path):
        """Helper to save results to JSON for the next step in the pipeline."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"💾 Transcript saved to: {output_path}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="pipeline_data")
    parser.add_argument("--model", default="small", help="tiny | base | small | medium | large-v3 (default: small)")
    parser.add_argument("--language", default=None, help="Language code (e.g. hi, en); omit to auto-detect")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args()

    # 1. Setup paths (Matching the folder structure from Step 1)
    WORKSPACE_DIR = Path(args.workspace)
    AUDIO_FILE = WORKSPACE_DIR / "audio" / "audio.wav"
    OUTPUT_FILE = WORKSPACE_DIR / "transcription.json"

    if not AUDIO_FILE.exists():
        print(f"❌ Audio file not found at {AUDIO_FILE}")
        print("   Did you run video_ingestion.py first?")
        sys.exit(1)

    # 2. Initialize Transcriber
    # NOTE: CUDA transcription requires a working CUDA + cuDNN runtime.
    # If cuDNN is missing/misconfigured, the backend can abort the process.
    if args.device == "cpu":
        use_cuda = False
    else:
        _configure_cuda_runtime()
        use_cuda = _cudnn_available()
        if args.device == "cuda" and not use_cuda:
            print("⚠️  CUDA requested but cuDNN was not found; falling back to CPU.")
    device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"

    if use_cuda:
        print("⚡ Using CUDA (cuDNN detected).")
    else:
        print("⚠️  Using CPU. For GPU, install a compatible cuDNN (e.g., libcudnn_ops.so.9*) and put it on LD_LIBRARY_PATH.")

    transcriber = AudioTranscriber(model_size=args.model, device=device, compute_type=compute_type)

    # 3. Run Transcription
    transcript_data = transcriber.transcribe(AUDIO_FILE, language=args.language, beam_size=args.beam_size)

    # 4. Save
    transcriber.save_to_json(transcript_data, OUTPUT_FILE)
