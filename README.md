# Video Dubbing Pipeline

A production-ready video dubbing system using ElevenLabs API with support for chunked processing, multi-speaker detection, and audio synchronization.

## Features

- **Chunked Processing**: Splits videos into segments for better lip-sync accuracy
- **Multi-Speaker Detection**: Supports up to 20 speakers per video
- **Audio Time-Stretching**: Ensures dubbed audio matches original video duration
- **API Key Rotation**: Supports multiple API keys for rate limit management
- **Optional Caching**: Reduces API costs on retries and reprocessing

## Requirements

- Python 3.8+
- FFmpeg (must be installed and in PATH)
- ElevenLabs API key

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Basic usage
ELEVENLABS_API_KEY="your_api_key" python dubbing.py input/video.mp4 source_lang target_lang

# Example: Hindi to English
ELEVENLABS_API_KEY="your_api_key" python dubbing.py input/video.mp4 hi en
```

Place your input videos in the `input/` folder.

### Batch Processing (Optional)

To process multiple videos in parallel, use the helper script:

```bash
export ELEVENLABS_API_KEY="your_api_key"
./batch_dub.sh hi en 4
```

Processes all videos in `input/` with up to 4 parallel jobs. Logs saved in `logs/`.

## Configuration

Edit `USER_CONFIG` in `dubbing.py` to customize:

```python
USER_CONFIG = {
    "num_speakers": 20,         # Max speakers (0=auto, max 20)
    "movie_mode": True,         # Optimize for movies/TV
    "chunk_duration": 60,       # Seconds per chunk
    "chunk_mode": True,         # Enable chunked processing
    "use_cache": False,         # Enable caching
}
```

## Output

Dubbed videos are saved to `output/` by default.

Output format: `dubbed_{original_name}_{target_lang}.mp4`

## License

MIT
