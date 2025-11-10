# Bilibrinko Project - AI Agent Instructions

## Project Overview
Smart voice assistant with keyword spotting (KWS) and voice activity detection (VAD) for Russian language. Architecture similar to Yandex Station: always listening for wake words, then records complete utterances using powerful Whisper models.

## Architecture

### Two-Stage Recognition System
1. **Background Monitoring (KWS)**: Tiny Whisper model continuously checks 2-second audio chunks for wake words
2. **Active Recording (VAD)**: When wake word detected, accumulates audio until 1.5s silence pause
3. **Final Transcription**: Medium Whisper model processes complete utterance for maximum accuracy

### Key Components
- **KWS (Keyword Spotting)**: Detects wake words ["алиса", "привет", "слушай", "эй"] using tiny model
- **VAD (Voice Activity Detection)**: Monitors silence to automatically end recording after complete sentence
- **Buffer System**: Accumulates audio chunks during recording to capture full statements without cutoffs

### Legacy Docker Implementation (Not Currently Used)
- **docker-compose.yaml**: Speaches AI service with GPU support (WebSocket endpoint had auth issues)
- **stream_test.py**: Old WebSocket-based client (HTTP 403 error, deprecated)

## Key Files

- **`stream_transcribe.py`**: Main voice assistant with KWS + VAD architecture
- **`requirements.txt`**: Python dependencies (openai-whisper, sounddevice, numpy, torch)
- **`transcribe.py`**: Empty placeholder file
- **`docker-compose.yaml`**: Legacy Speaches AI Docker setup (deprecated)
- **`stream_test.py`**: Deprecated WebSocket client (HTTP 403 error)

## Developer Workflows

### First-Time Setup
```powershell
pip install -r requirements.txt
```

### Running Voice Assistant
```powershell
python stream_transcribe.py
```

The assistant will:
1. Download models on first run (~140MB for tiny, ~1.5GB for medium)
2. Enter listening mode for wake words
3. Say "алиса", "привет", "слушай", or "эй" to activate
4. Speak your full sentence/question
5. Auto-detects end of speech (1.5s silence) and transcribes
6. Returns to listening mode

Controls:
- Wake words: "алиса", "привет", "слушай", "эй"
- Auto-stop: 1.5 seconds of silence
- Manual stop: Ctrl+C

### Legacy Docker Workflow (Deprecated)
```powershell
docker-compose up -d      # Start Speaches container
python stream_test.py     # Run old WebSocket client (currently returns HTTP 403)
```

## Project-Specific Conventions

### Audio Configuration
- **Sample Rate**: Always 16kHz (`SAMPLE_RATE = 16000`)
- **KWS Chunks**: 2-second windows for fast keyword detection
- **VAD Silence Threshold**: 300 amplitude units (below = silence)
- **VAD Silence Duration**: 1.5 seconds to confirm end of speech
- **Audio Format**: mono, int16, PCM converted to float32 for Whisper
- Whisper expects normalized float32 audio (-1.0 to 1.0), convert via `audio / 32768.0`

### State Machine Pattern
- Two modes: `is_listening=False` (KWS mode) and `is_listening=True` (recording mode)
- KWS mode: Continuously checks 2s windows with tiny model for wake words
- Recording mode: Accumulates all audio in buffer until silence detected
- Automatic transition between modes based on keyword detection and VAD

### Model Usage
- **Tiny Model**: KWS only - fast checks for wake words in background
- **Medium Model**: Final transcription - processes complete buffered utterance
- Never use medium model for KWS (too slow, defeats real-time purpose)

### Russian Language
- Code comments are in Russian (Cyrillic)
- Maintain this convention when adding comments
- Console output uses emoji prefixes: 🎙 for connection status, 🧠 for transcription results

## Dependencies

### Python Packages
- `openai-whisper`: Core Whisper models (tiny for KWS, medium for transcription)
- `sounddevice`: Microphone capture
- `numpy`: Audio data manipulation
- `torch`: PyTorch backend for Whisper models

### System Requirements
- Python 3.8+
- Microphone access
- ~1.7GB disk space (tiny + medium models)
- CPU-only mode (no GPU required, but GPU accelerates medium model)

## Known Patterns

### Error Handling
- WebSocket receive uses `asyncio.TimeoutError` catch to prevent blocking
- No explicit error handling for audio device failures - improve this if adding robustness

### Unused Code
- `MicrophoneStreamTrack` class with WebRTC support is defined but not used
- Current implementation uses simpler `sounddevice` direct recording
- Consider this class if implementing WebRTC peer connections

## Development Notes

- The project is in early development stage (only one active script)
- No tests, configuration files, or documentation yet
- GPU is reserved in Docker but not strictly required (can modify for CPU-only)
