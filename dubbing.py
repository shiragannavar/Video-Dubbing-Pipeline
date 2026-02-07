#!/usr/bin/env python3
"""
Video Dubbing Pipeline using ElevenLabs API
============================================

A production-ready video dubbing system with:
- Multi-API key rotation with rate limiting
- Chunked processing for better lip-sync accuracy
- Audio time-stretching for perfect synchronization
- Optional caching to reduce API costs
- Support for large files (1GB+)

Usage:
    python dubbing.py <input_video> <source_lang> <target_lang>

Environment Variables:
    ELEVENLABS_API_KEY      - Your ElevenLabs API key (required)
    ELEVENLABS_API_KEY_1    - Additional API key for rotation (optional)
    ELEVENLABS_API_KEY_2    - Additional API key for rotation (optional)

Example:
    ELEVENLABS_API_KEY="your_key" python dubbing.py video.mp4 hi en
"""

import os
import sys
import time
import json
import asyncio
import subprocess
import tempfile
import shutil
import hashlib
import sqlite3
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from elevenlabs.client import ElevenLabs
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests


# ============================================================================
# USER CONFIGURATION - Edit these settings as needed
# ============================================================================

USER_CONFIG = {
    # Speaker detection
    "num_speakers": 20,         # Max speakers to detect (0=auto, max 20)
    "movie_mode": True,         # Optimize for movies/TV (multiple speakers)
    
    # Output
    "output_dir": "output",
    
    # Voice
    "use_voice_library": False, # Use voice library for consistency
    "voice_preset": "default",  # Voice preset
    
    # Processing
    "chunk_duration": 60,       # Seconds per chunk (longer = better speaker detection)
    "chunk_overlap": 0.0,       # Overlap between chunks
    "chunk_mode": True,         # Split video into chunks for better lip-sync
    "max_wait_time": 7200,      # Max wait for dubbing (seconds)
    
    # Cache (reduces API costs on retries)
    "use_cache": False,         # Enable dubbing cache
    "organization_id": None,    # For multi-tenant isolation
}


# ============================================================================
# Dubbing Cache System - Reuse previously dubbed audio chunks
# ============================================================================

class DubbingCache:
    """
    Caches dubbed audio chunks to avoid re-dubbing identical content.
    
    Cache key is computed from:
    - SHA-256 fingerprint of audio content
    - Source language
    - Target language
    - Number of speakers
    
    This can significantly reduce ElevenLabs API costs when:
    - Same video is re-submitted for dubbing
    - Same content is dubbed to different languages (partial cache hit)
    - Failed jobs are retried
    """
    
    CACHE_DIR = Path("uploads/dubbing_cache")
    DB_PATH = Path("uploads/dubbing_cache/cache.db")
    
    # SQLite connection timeout and retry settings for concurrent access
    SQLITE_BUSY_TIMEOUT_MS = 30000  # 30 seconds
    SQLITE_MAX_RETRIES = 3
    
    def __init__(self, organization_id: Optional[int] = None):
        self.organization_id = organization_id
        self._ensure_cache_dir()
        self._init_db()
    
    def _ensure_cache_dir(self):
        """Create cache directory if it doesn't exist, with per-organization subdirectory"""
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Create per-organization subdirectory for file isolation
        org_dir = self._get_org_cache_dir()
        org_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_org_cache_dir(self) -> Path:
        """Get organization-specific cache directory for file isolation"""
        if self.organization_id is not None:
            return self.CACHE_DIR / f"org_{self.organization_id}"
        return self.CACHE_DIR / "global"
    
    def _get_db_connection(self) -> sqlite3.Connection:
        """Get SQLite connection with WAL mode and busy timeout for concurrent access"""
        conn = sqlite3.connect(str(self.DB_PATH), timeout=self.SQLITE_BUSY_TIMEOUT_MS / 1000)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={self.SQLITE_BUSY_TIMEOUT_MS}")
        return conn
    
    def _execute_with_retry(self, operation, *args, **kwargs):
        """Execute database operation with retry on lock errors"""
        last_error = None
        for attempt in range(self.SQLITE_MAX_RETRIES):
            try:
                return operation(*args, **kwargs)
            except sqlite3.OperationalError as e:
                if "database is locked" in str(e).lower():
                    last_error = e
                    time.sleep(0.5 * (attempt + 1))  # Exponential backoff
                    continue
                raise
        raise last_error if last_error else RuntimeError("Max retries exceeded")
    
    def _init_db(self):
        """Initialize SQLite database for cache metadata with WAL mode"""
        conn = self._get_db_connection()
        cursor = conn.cursor()
        
        # Create cache table if not exists
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dubbing_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                organization_id INTEGER,
                content_fingerprint TEXT NOT NULL,
                source_language TEXT NOT NULL,
                target_language TEXT NOT NULL,
                num_speakers INTEGER NOT NULL,
                cached_file_path TEXT NOT NULL,
                original_duration REAL,
                dubbed_duration REAL,
                dubbing_id TEXT,
                hit_count INTEGER DEFAULT 0,
                file_size_bytes INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(organization_id, content_fingerprint, source_language, target_language, num_speakers)
            )
        """)
        
        # Create indexes for fast lookup
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_lookup 
            ON dubbing_cache(organization_id, content_fingerprint, source_language, target_language, num_speakers)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_fingerprint 
            ON dubbing_cache(content_fingerprint)
        """)
        
        conn.commit()
        conn.close()
    
    def compute_fingerprint(self, audio_path: str) -> str:
        """
        Compute SHA-256 fingerprint of audio content.
        Uses partial hashing for large files (head + middle + tail + size).
        """
        file_size = os.path.getsize(audio_path)
        chunk_size = 64 * 1024  # 64KB chunks
        
        hasher = hashlib.sha256()
        
        with open(audio_path, 'rb') as f:
            # Read head
            head = f.read(chunk_size)
            hasher.update(head)
            
            # Read middle (for files > 128KB)
            if file_size > chunk_size * 2:
                mid_offset = file_size // 2 - chunk_size // 2
                f.seek(mid_offset)
                mid = f.read(chunk_size)
                hasher.update(mid)
            
            # Read tail (for files > 64KB)
            if file_size > chunk_size:
                f.seek(-chunk_size, 2)  # From end
                tail = f.read(chunk_size)
                hasher.update(tail)
        
        # Include file size in hash
        hasher.update(str(file_size).encode())
        
        return hasher.hexdigest()
    
    def get_cache_key(self, fingerprint: str, source_lang: str, target_lang: str, num_speakers: int) -> str:
        """Generate a unique cache key string"""
        return f"{fingerprint}_{source_lang}_{target_lang}_{num_speakers}"
    
    def lookup(
        self,
        audio_path: str,
        source_language: str,
        target_language: str,
        num_speakers: int = 1
    ) -> Optional[Dict]:
        """
        Look up cached dubbed audio for the given content and parameters.
        
        Returns:
            Dict with 'cached_file_path', 'dubbing_id', etc. if found
            None if not in cache
        """
        try:
            fingerprint = self.compute_fingerprint(audio_path)
            
            conn = self._get_db_connection()
            cursor = conn.cursor()
            
            # Look up in cache (multi-tenant isolated)
            if self.organization_id is not None:
                cursor.execute("""
                    SELECT id, cached_file_path, dubbing_id, original_duration, dubbed_duration, hit_count
                    FROM dubbing_cache
                    WHERE organization_id = ? AND content_fingerprint = ? 
                    AND source_language = ? AND target_language = ? AND num_speakers = ?
                """, (self.organization_id, fingerprint, source_language, target_language, num_speakers))
            else:
                # Global lookup (no organization isolation)
                cursor.execute("""
                    SELECT id, cached_file_path, dubbing_id, original_duration, dubbed_duration, hit_count
                    FROM dubbing_cache
                    WHERE content_fingerprint = ? 
                    AND source_language = ? AND target_language = ? AND num_speakers = ?
                    AND organization_id IS NULL
                """, (fingerprint, source_language, target_language, num_speakers))
            
            row = cursor.fetchone()
            
            if row:
                cache_id, cached_path, dubbing_id, orig_dur, dub_dur, hit_count = row
                
                # Verify cached file still exists
                if os.path.exists(cached_path):
                    # Update hit count and last accessed
                    cursor.execute("""
                        UPDATE dubbing_cache 
                        SET hit_count = hit_count + 1, last_accessed_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                    """, (cache_id,))
                    conn.commit()
                    conn.close()
                    
                    log_progress(f"Cache HIT! Reusing cached dubbed audio (hit #{hit_count + 1})", 0)
                    
                    return {
                        "cached": True,
                        "cached_file_path": cached_path,
                        "dubbing_id": dubbing_id,
                        "original_duration": orig_dur,
                        "dubbed_duration": dub_dur,
                        "hit_count": hit_count + 1,
                        "fingerprint": fingerprint
                    }
                else:
                    # Cached file was deleted, remove stale entry
                    cursor.execute("DELETE FROM dubbing_cache WHERE id = ?", (cache_id,))
                    conn.commit()
                    log_progress(f"Cache entry stale (file missing), will re-dub", 0)
            
            conn.close()
            return None
            
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e).lower():
                log_progress(f"Cache lookup: database locked, proceeding without cache", 0)
            else:
                log_progress(f"Cache lookup error (will proceed without cache): {e}", 0)
            return None
        except Exception as e:
            log_progress(f"Cache lookup error (will proceed without cache): {e}", 0)
            return None
    
    def store(
        self,
        audio_path: str,
        source_language: str,
        target_language: str,
        num_speakers: int,
        dubbed_audio_path: str,
        dubbing_id: Optional[str] = None,
        original_duration: Optional[float] = None,
        dubbed_duration: Optional[float] = None
    ) -> bool:
        """
        Store dubbed audio in cache for future reuse.
        
        Args:
            audio_path: Original audio file path (used for fingerprinting)
            source_language: Source language code
            target_language: Target language code
            num_speakers: Number of speakers
            dubbed_audio_path: Path to the dubbed audio file to cache
            dubbing_id: ElevenLabs dubbing project ID
            original_duration: Duration of original audio
            dubbed_duration: Duration of dubbed audio
        
        Returns:
            True if successfully cached, False otherwise
        """
        try:
            fingerprint = self.compute_fingerprint(audio_path)
            
            # Create unique cached file path in org-specific directory
            # This prevents cross-tenant file collisions
            cache_key = self.get_cache_key(fingerprint, source_language, target_language, num_speakers)
            cached_filename = f"{cache_key[:32]}_{target_language}.mp3"
            org_cache_dir = self._get_org_cache_dir()
            org_cache_dir.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
            cached_path = org_cache_dir / cached_filename
            
            # Copy dubbed audio to cache directory
            shutil.copy2(dubbed_audio_path, str(cached_path))
            file_size = os.path.getsize(str(cached_path))
            
            conn = self._get_db_connection()
            cursor = conn.cursor()
            
            # Insert or replace cache entry
            cursor.execute("""
                INSERT OR REPLACE INTO dubbing_cache 
                (organization_id, content_fingerprint, source_language, target_language, 
                 num_speakers, cached_file_path, dubbing_id, original_duration, 
                 dubbed_duration, file_size_bytes, hit_count, created_at, last_accessed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """, (
                self.organization_id, fingerprint, source_language, target_language,
                num_speakers, str(cached_path), dubbing_id, original_duration,
                dubbed_duration, file_size
            ))
            
            conn.commit()
            conn.close()
            
            log_progress(f"Cached dubbed audio for future reuse: {cached_filename}", 0)
            return True
            
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e).lower():
                log_progress(f"Cache store: database locked, caching skipped", 0)
            else:
                log_progress(f"Cache store error (non-fatal): {e}", 0)
            return False
        except Exception as e:
            log_progress(f"Cache store error (non-fatal): {e}", 0)
            return False
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        try:
            conn = self._get_db_connection()
            cursor = conn.cursor()
            
            if self.organization_id is not None:
                cursor.execute("""
                    SELECT COUNT(*), COALESCE(SUM(hit_count), 0), COALESCE(SUM(file_size_bytes), 0)
                    FROM dubbing_cache WHERE organization_id = ?
                """, (self.organization_id,))
            else:
                cursor.execute("""
                    SELECT COUNT(*), COALESCE(SUM(hit_count), 0), COALESCE(SUM(file_size_bytes), 0)
                    FROM dubbing_cache
                """)
            
            row = cursor.fetchone()
            conn.close()
            
            total_entries, total_hits, total_size = row
            return {
                "total_entries": total_entries,
                "total_hits": total_hits,
                "total_size_mb": total_size / (1024 * 1024) if total_size else 0,
                "organization_id": self.organization_id
            }
        except Exception as e:
            return {"error": str(e)}
    
    def cleanup_old_entries(self, max_age_days: int = 30, max_size_mb: int = 10000) -> int:
        """
        Clean up old or excessive cache entries.
        
        Args:
            max_age_days: Remove entries older than this
            max_size_mb: Target max cache size in MB
        
        Returns:
            Number of entries removed
        """
        try:
            conn = self._get_db_connection()
            cursor = conn.cursor()
            
            # Remove entries older than max_age_days
            cursor.execute("""
                SELECT id, cached_file_path FROM dubbing_cache
                WHERE last_accessed_at < datetime('now', ? || ' days')
            """, (f"-{max_age_days}",))
            
            old_entries = cursor.fetchall()
            removed = 0
            
            for entry_id, cached_path in old_entries:
                try:
                    if os.path.exists(cached_path):
                        os.remove(cached_path)
                    cursor.execute("DELETE FROM dubbing_cache WHERE id = ?", (entry_id,))
                    removed += 1
                except Exception:
                    pass
            
            conn.commit()
            conn.close()
            
            log_progress(f"Cache cleanup: removed {removed} old entries", 0)
            return removed
            
        except Exception as e:
            log_progress(f"Cache cleanup error: {e}", 0)
            return 0


# ============================================================================
# Configuration - Extended timeouts for large files
# ============================================================================

DEFAULT_CONFIG = {
    "chunk_duration": 300,      # 5 minutes per chunk
    "chunk_overlap": 2.0,       # 2 second overlap for seamless stitching
    "max_concurrent": 5,        # Use all 5 API keys
    "requests_per_minute": 100, # Rate limit per key
    "poll_interval": 10,        # Poll every 10 seconds
    "max_wait_time": 7200,      # 2 hours max per chunk (extended for 3GB+ files)
    "audio_format": "mp3",
    "sample_rate": 44100,
    "audio_channels": 2,
    "audio_bitrate": "192k",
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class AudioChunk:
    chunk_id: int
    start_time: float
    end_time: float
    duration: float
    audio_path: str
    dubbed_path: Optional[str] = None
    trimmed_path: Optional[str] = None
    status: str = "pending"
    error_message: Optional[str] = None
    api_key_index: int = 0
    dubbing_id: Optional[str] = None
    no_keys_available: bool = False


@dataclass
class ProcessingMetrics:
    total_chunks: int = 0
    completed_chunks: int = 0
    failed_chunks: int = 0
    api_calls: int = 0
    errors: List[str] = field(default_factory=list)


# ============================================================================
# Helper Functions
# ============================================================================

def log_progress(message: str, progress: int = 0):
    print(json.dumps({
        "type": "progress",
        "message": message,
        "progress": progress
    }), flush=True)


def run_ffmpeg(args: List[str], timeout: int = 600) -> Tuple[bool, str]:
    """Run ffmpeg command with timeout"""
    try:
        cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error'] + args
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        if result.returncode != 0:
            return False, result.stderr
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "FFmpeg timeout"
    except Exception as e:
        return False, str(e)


def run_ffprobe(args: List[str]) -> Tuple[bool, str]:
    """Run ffprobe command and return output with proper error handling"""
    try:
        cmd = ['ffprobe', '-v', 'error'] + args
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            stderr = result.stderr.strip() if result.stderr else "Unknown ffprobe error"
            log_progress(f"FFprobe error: {stderr}", 0)
            return False, stderr
        return True, result.stdout
    except subprocess.TimeoutExpired:
        log_progress("FFprobe timeout after 30 seconds", 0)
        return False, "FFprobe timeout"
    except FileNotFoundError:
        log_progress("FFprobe not found - ensure FFmpeg is installed", 0)
        return False, "FFprobe not found"
    except Exception as e:
        log_progress(f"FFprobe exception: {e}", 0)
        return False, str(e)


def get_media_duration(file_path: str) -> float:
    """Get duration of media file in seconds with robust error handling"""
    if not os.path.exists(file_path):
        log_progress(f"Duration check: file not found: {file_path}", 0)
        return 0.0
    
    success, output = run_ffprobe([
        '-show_entries', 'format=duration',
        '-of', 'json',
        '-i', file_path
    ])
    
    if success:
        try:
            data = json.loads(output)
            duration = float(data.get('format', {}).get('duration', 0))
            if duration > 0:
                return duration
            else:
                log_progress(f"Duration check: invalid duration value for {file_path}", 0)
        except json.JSONDecodeError as e:
            log_progress(f"Duration check: JSON parse error: {e}", 0)
        except (KeyError, ValueError, TypeError) as e:
            log_progress(f"Duration check: data extraction error: {e}", 0)
    
    # Fallback: try alternative ffprobe method with stream duration
    success2, output2 = run_ffprobe([
        '-show_entries', 'stream=duration',
        '-select_streams', 'a:0',
        '-of', 'json',
        '-i', file_path
    ])
    
    if success2:
        try:
            data = json.loads(output2)
            streams = data.get('streams', [])
            if streams and 'duration' in streams[0]:
                return float(streams[0]['duration'])
        except Exception:
            pass
    
    log_progress(f"Duration check: failed to get duration for {file_path}", 0)
    return 0.0


def get_file_size(file_path: str) -> int:
    """Get file size in bytes"""
    try:
        return os.path.getsize(file_path)
    except:
        return 0


def check_disk_space(required_bytes: int, path: str = "/tmp") -> Tuple[bool, str]:
    """Check if there's enough disk space for processing"""
    try:
        import shutil
        total, used, free = shutil.disk_usage(path)
        # Require at least 2x the file size for processing + 1GB buffer
        required_with_buffer = required_bytes * 2 + 1_000_000_000
        if free < required_with_buffer:
            return False, f"Insufficient disk space: {free/1_000_000_000:.1f}GB free, need {required_with_buffer/1_000_000_000:.1f}GB"
        return True, f"Disk space OK: {free/1_000_000_000:.1f}GB free"
    except Exception as e:
        return True, f"Could not check disk space: {e}"  # Proceed if check fails


def extract_full_audio(video_path: str, audio_path: str, sample_rate: int = 44100) -> Tuple[bool, str]:
    """Extract audio from video as high-quality MP3 for processing (saves disk space)
    Returns: (success, error_message)"""
    file_size = get_file_size(video_path)
    # Dynamic timeout: base 10 min + 30s per 100MB, scaled for large files
    # 3GB file: 600 + (30 * 30) = 1500s = 25 min
    # Extended cap for very large files
    timeout = 600 + int(file_size / 100_000_000) * 30
    if file_size > 3_000_000_000:  # >3GB
        timeout = max(timeout, 7200)  # Minimum 2 hours
    elif file_size > 1_000_000_000:  # >1GB  
        timeout = max(timeout, 3600)  # Minimum 1 hour
    timeout = min(timeout, 14400)  # Cap at 4 hours
    
    log_progress(f"Extracting audio (timeout: {timeout}s)...", 12)
    
    # Use MP3 instead of WAV to save significant disk space
    # A 34-min video: WAV ~4GB, MP3 ~50MB
    success, error = run_ffmpeg([
        '-i', video_path,
        '-vn',
        '-acodec', 'libmp3lame',
        '-ab', '192k',
        '-ar', str(sample_rate),
        '-ac', '2',
        audio_path
    ], timeout=timeout)
    
    if not success:
        log_progress(f"Audio extraction failed: {error}", 12)
        return False, error
    return True, ""


def split_audio_chunk(input_path: str, output_path: str, start: float, duration: float) -> Tuple[bool, str]:
    """Extract audio chunk from full audio file with accurate seeking
    Returns: (success, error_message)
    
    Note: Uses re-encoding for sample-accurate cuts to avoid sync drift.
    Stream copy would be faster but can cause boundary drift with MP3.
    """
    # Use accurate seeking: -ss AFTER -i for sample-accurate cuts
    # This is slower but prevents sync drift that could occur with stream copy
    success, error = run_ffmpeg([
        '-i', input_path,
        '-ss', str(start),  # -ss after -i = accurate seeking
        '-t', str(duration),
        '-acodec', 'libmp3lame',
        '-ab', '192k',
        '-ar', '44100',
        '-ac', '2',
        output_path
    ], timeout=600)  # 10 minutes for accurate extraction
    return success, error if not success else ""


def trim_audio_start(input_path: str, output_path: str, trim_seconds: float) -> Tuple[bool, str]:
    """Trim the beginning of an audio file and convert to normalized PCM WAV
    Returns: (success, error_message)"""
    duration = get_media_duration(input_path)
    
    if trim_seconds <= 0 or duration <= trim_seconds:
        success, error = run_ffmpeg([
            '-i', input_path,
            '-acodec', 'pcm_s16le',
            '-ar', '44100',
            '-ac', '2',
            output_path
        ], timeout=300)
        return success, error if not success else ""
    
    success, error = run_ffmpeg([
        '-ss', str(trim_seconds),
        '-i', input_path,
        '-acodec', 'pcm_s16le',
        '-ar', '44100',
        '-ac', '2',
        output_path
    ], timeout=300)
    return success, error if not success else ""


def time_stretch_audio(input_path: str, output_path: str, target_duration: float) -> Tuple[bool, str]:
    """
    Time-stretch audio to match a target duration for perfect lipsync.
    Uses FFmpeg's atempo filter which preserves pitch while changing speed.
    
    Args:
        input_path: Path to input audio file
        output_path: Path to output audio file
        target_duration: Desired duration in seconds
    
    Returns: (success, error_message)
    """
    source_duration = get_media_duration(input_path)
    
    if source_duration <= 0 or target_duration <= 0:
        return False, "Invalid duration for time stretching"
    
    # Calculate the tempo factor needed
    # atempo > 1.0 speeds up (shorter), atempo < 1.0 slows down (longer)
    tempo_factor = source_duration / target_duration
    
    # Check if stretching is even needed (within 0.5% tolerance)
    if abs(tempo_factor - 1.0) < 0.005:
        # Just copy the file, no stretching needed
        try:
            shutil.copy2(input_path, output_path)
            return True, ""
        except Exception as e:
            return False, str(e)
    
    log_progress(f"Time-stretching audio: {source_duration:.2f}s -> {target_duration:.2f}s (factor: {tempo_factor:.3f})", 0)
    
    # FFmpeg atempo filter only accepts values between 0.5 and 2.0
    # For larger changes, we need to chain multiple atempo filters
    atempo_filters = []
    remaining_factor = tempo_factor
    
    while remaining_factor > 2.0:
        atempo_filters.append("atempo=2.0")
        remaining_factor /= 2.0
    
    while remaining_factor < 0.5:
        atempo_filters.append("atempo=0.5")
        remaining_factor /= 0.5
    
    # Add the final adjustment
    atempo_filters.append(f"atempo={remaining_factor:.6f}")
    
    filter_chain = ",".join(atempo_filters)
    
    success, error = run_ffmpeg([
        '-i', input_path,
        '-filter:a', filter_chain,
        '-acodec', 'libmp3lame',
        '-ab', '192k',
        '-ar', '44100',
        '-ac', '2',
        output_path
    ], timeout=600)
    
    if success:
        # Verify the output duration is close to target
        output_duration = get_media_duration(output_path)
        duration_error = abs(output_duration - target_duration)
        if duration_error > 0.5:
            log_progress(f"Warning: Time-stretch result {output_duration:.2f}s differs from target {target_duration:.2f}s by {duration_error:.2f}s", 0)
    
    return success, error if not success else ""


def concatenate_audio_files(input_files: List[str], output_path: str, use_stream_copy: bool = False) -> Tuple[bool, str]:
    """Concatenate audio files with optional stream copy for speed
    Returns: (success, error_message)
    
    Args:
        use_stream_copy: If True, uses -c copy for faster concatenation (requires same codec/format)
    """
    if not input_files:
        return False, "No input files provided"
    
    if len(input_files) == 1:
        if use_stream_copy:
            # Just copy the file directly
            import shutil
            try:
                shutil.copy2(input_files[0], output_path)
                return True, ""
            except Exception as e:
                return False, str(e)
        else:
            success, error = run_ffmpeg([
                '-i', input_files[0],
                '-acodec', 'aac',
                '-ab', '192k',
                '-ar', '44100',
                '-ac', '2',
                output_path
            ], timeout=600)
            return success, error if not success else ""
    
    concat_file = Path(output_path).parent / "concat_list.txt"
    try:
        with open(concat_file, 'w') as f:
            for path in input_files:
                escaped_path = str(Path(path).absolute()).replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")
        
        # Dynamic timeout: shorter for stream copy, longer for re-encoding
        if use_stream_copy:
            timeout = 60 + (len(input_files) * 5)  # 5s per file with stream copy
            timeout = max(timeout, 120)  # Minimum 2 minutes
            timeout = min(timeout, 600)  # Cap at 10 minutes
        else:
            timeout = 60 + (len(input_files) * 30)
            timeout = max(timeout, 600)  # Minimum 10 minutes
            timeout = min(timeout, 7200)  # Cap at 2 hours
        
        if use_stream_copy:
            # Stream copy - much faster, requires same codec across all inputs
            success, error = run_ffmpeg([
                '-f', 'concat',
                '-safe', '0',
                '-i', str(concat_file),
                '-c', 'copy',  # Stream copy - no re-encoding
                output_path
            ], timeout=timeout)
            
            if not success:
                # Fallback to re-encoding if stream copy fails
                log_progress("Stream copy concat failed, falling back to re-encode...", 0)
                timeout = 60 + (len(input_files) * 30)
                timeout = max(timeout, 600)
                success, error = run_ffmpeg([
                    '-f', 'concat',
                    '-safe', '0',
                    '-i', str(concat_file),
                    '-acodec', 'aac',
                    '-ab', '192k',
                    '-ar', '44100',
                    '-ac', '2',
                    output_path
                ], timeout=timeout)
        else:
            success, error = run_ffmpeg([
                '-f', 'concat',
                '-safe', '0',
                '-i', str(concat_file),
                '-acodec', 'aac',
                '-ab', '192k',
                '-ar', '44100',
                '-ac', '2',
                output_path
            ], timeout=timeout)
        
        return success, error if not success else ""
    finally:
        if concat_file.exists():
            concat_file.unlink()


def split_video_chunk(input_path: str, output_path: str, start: float, duration: float) -> Tuple[bool, str]:
    """Extract a video chunk with re-encoding for clean cuts
    Returns: (success, error_message)
    """
    success, error = run_ffmpeg([
        '-ss', str(start),
        '-i', input_path,
        '-t', str(duration),
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '18',  # High quality
        '-c:a', 'aac',
        '-b:a', '192k',
        '-avoid_negative_ts', 'make_zero',
        output_path
    ], timeout=600)
    return success, error if not success else ""


def concatenate_video_files(input_files: List[str], output_path: str) -> Tuple[bool, str]:
    """Concatenate video files using concat demuxer with re-encoding for seamless joins
    Returns: (success, error_message)
    """
    if not input_files:
        return False, "No input files provided"
    
    if len(input_files) == 1:
        try:
            shutil.copy2(input_files[0], output_path)
            return True, ""
        except Exception as e:
            return False, str(e)
    
    concat_file = Path(output_path).parent / "video_concat_list.txt"
    try:
        with open(concat_file, 'w') as f:
            for path in input_files:
                escaped_path = str(Path(path).absolute()).replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")
        
        # Calculate timeout based on number of files
        timeout = 120 + (len(input_files) * 60)
        timeout = min(timeout, 7200)  # Cap at 2 hours
        
        # Use concat demuxer with re-encoding for seamless joins
        success, error = run_ffmpeg([
            '-f', 'concat',
            '-safe', '0',
            '-i', str(concat_file),
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '18',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-movflags', '+faststart',
            output_path
        ], timeout=timeout)
        
        return success, error if not success else ""
    finally:
        if concat_file.exists():
            concat_file.unlink()


def mux_audio_video(video_path: str, audio_path: str, output_path: str) -> Tuple[bool, str]:
    """Mux new audio with original video, copying video stream with proper AV sync
    Returns: (success, error_message)"""
    
    # Ensure output directory exists
    output_dir = Path(output_path).parent
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return False, f"Failed to create output directory {output_dir}: {e}"
    
    file_size = get_file_size(video_path)
    
    # Dynamic timeout based on file size - extended for 3GB+ files
    if file_size > 3_000_000_000:  # >3GB
        timeout = 14400  # 4 hours
    elif file_size > 1_000_000_000:  # >1GB
        timeout = 7200  # 2 hours
    elif file_size > 500_000_000:  # >500MB
        timeout = 3600  # 1 hour
    elif file_size > 100_000_000:  # >100MB
        timeout = 1800  # 30 minutes
    else:
        timeout = 900  # 15 minutes
    
    # Get video duration for proper sync handling
    video_duration = get_media_duration(video_path)
    audio_duration = get_media_duration(audio_path)
    
    log_progress(f"Muxing video (timeout: {timeout}s, size: {file_size/1_000_000:.0f}MB, video: {video_duration:.1f}s, audio: {audio_duration:.1f}s)...", 92)
    
    # Build FFmpeg args with industry-best AV sync handling
    # Key sync parameters:
    # -fflags +genpts: Regenerate presentation timestamps for perfect sync
    # -async 1: Audio sync correction at start
    # asetpts=PTS-STARTPTS: Reset audio timestamps from zero
    # aresample=async=1000:first_pts=0: Aggressive audio sync correction (1000 samples tolerance)
    # -vsync cfr: Constant frame rate for consistent timing
    
    ffmpeg_args = [
        '-fflags', '+genpts',
        '-i', video_path,
        '-i', audio_path,
        '-c:v', 'copy',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-af', 'asetpts=PTS-STARTPTS,aresample=async=1000:first_pts=0',
        '-map', '0:v:0',
        '-map', '1:a:0',
        '-vsync', 'cfr',
        '-async', '1',
        '-movflags', '+faststart',
    ]
    
    # Intelligent length handling based on duration comparison
    if video_duration > 0 and audio_duration > 0:
        duration_diff = audio_duration - video_duration
        if duration_diff > 0.5:
            # Audio is longer than video - use -shortest to trim audio to video length
            log_progress(f"Audio is {duration_diff:.1f}s longer than video, using -shortest", 92)
            ffmpeg_args.append('-shortest')
        elif duration_diff < -0.5:
            # Audio is shorter than video - pad with silence to match video duration
            log_progress(f"Audio is {-duration_diff:.1f}s shorter than video, padding with silence", 92)
            # Replace audio filter with one that includes apad
            ffmpeg_args[ffmpeg_args.index('-af') + 1] = 'asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0,apad'
            ffmpeg_args.append('-shortest')
        # If durations match within 0.5s tolerance, no special handling needed
    
    ffmpeg_args.append(output_path)
    
    success, error = run_ffmpeg(ffmpeg_args, timeout=timeout)
    
    if not success:
        log_progress(f"Mux failed: {error}", 92)
        # Fallback: try simpler mux without advanced sync (for compatibility)
        log_progress("Trying fallback mux without advanced sync...", 92)
        fallback_args = [
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-map', '0:v:0',
            '-map', '1:a:0',
            '-movflags', '+faststart',
            output_path
        ]
        success, error = run_ffmpeg(fallback_args, timeout=timeout)
        if not success:
            log_progress(f"Fallback mux also failed: {error}", 92)
    
    return success, error if not success else ""


# ============================================================================
# API Key Manager
# ============================================================================

class APIKeyManager:
    """Manages multiple ElevenLabs API keys with rotation and rate limiting"""
    
    KEY_COOLDOWN_SECONDS = 120  # 2 minute cooldown after rate limit
    
    def __init__(self, requests_per_minute: int = 100):
        self.api_keys = self._load_api_keys()
        if not self.api_keys:
            raise ValueError("Voice synthesis API key not configured")
        
        self.requests_per_minute = requests_per_minute
        self.key_usage = {i: [] for i in range(len(self.api_keys))}
        self.clients = {i: ElevenLabs(api_key=key) for i, key in enumerate(self.api_keys)}
        self.current_index = 0
        self.key_cooldown_until = {}  # Per-key cooldown timestamps {key_index: timestamp}
        self.lock = asyncio.Lock()
        
        log_progress(f"Initialized with {len(self.api_keys)} API keys", 2)
    
    def _load_api_keys(self) -> List[str]:
        keys = []
        for i in range(1, 6):
            key = os.environ.get(f'ELEVENLABS_API_KEY_{i}')
            if key and len(key) > 10:
                keys.append(key)
        if not keys:
            key = os.environ.get('ELEVENLABS_API_KEY')
            if key and len(key) > 10:
                keys.append(key)
        return keys
    
    def _clean_old_requests(self, key_index: int):
        current_time = time.time()
        self.key_usage[key_index] = [
            t for t in self.key_usage[key_index] if current_time - t < 60
        ]
    
    def _can_use_key(self, key_index: int) -> bool:
        # Check if key is in cooldown
        if key_index in self.key_cooldown_until:
            if time.time() < self.key_cooldown_until[key_index]:
                return False
            else:
                # Cooldown expired, remove from cooldown
                del self.key_cooldown_until[key_index]
        
        self._clean_old_requests(key_index)
        return len(self.key_usage[key_index]) < self.requests_per_minute
    
    def mark_key_failed(self, key_index: int):
        """Mark a key as temporarily failed with per-key cooldown timestamp"""
        cooldown_until = time.time() + self.KEY_COOLDOWN_SECONDS
        self.key_cooldown_until[key_index] = cooldown_until
        log_progress(f"API key {key_index + 1} in cooldown for {self.KEY_COOLDOWN_SECONDS}s", 0)
    
    def get_available_key_count(self) -> int:
        """Count how many keys are currently available (not in cooldown)"""
        current_time = time.time()
        available = 0
        for i in range(len(self.api_keys)):
            if i not in self.key_cooldown_until or current_time >= self.key_cooldown_until[i]:
                available += 1
        return available
    
    def get_key_sync(self, max_wait_seconds: int = 180) -> Tuple[int, ElevenLabs]:
        """Get an available API key synchronously with bounded waiting and per-key cooldowns"""
        start_time = time.time()
        attempts = 0
        max_attempts = len(self.api_keys) * 10  # Try each key up to 10 times
        
        while attempts < max_attempts:
            elapsed = time.time() - start_time
            if elapsed > max_wait_seconds:
                log_progress(f"Key wait exceeded {max_wait_seconds}s, checking cooldowns...", 0)
                break  # Exit loop and try final fallback
            
            key_index = self.current_index % len(self.api_keys)
            self.current_index += 1
            attempts += 1
            
            if self._can_use_key(key_index):
                self.key_usage[key_index].append(time.time())
                return key_index, self.clients[key_index]
            
            time.sleep(0.5)
        
        # Final fallback: find key not in cooldown with lowest usage
        best_key = None
        best_usage = float('inf')
        current_time = time.time()
        
        for i in range(len(self.api_keys)):
            # Skip keys still in cooldown
            if i in self.key_cooldown_until and current_time < self.key_cooldown_until[i]:
                continue
            
            self._clean_old_requests(i)
            if len(self.key_usage[i]) < best_usage:
                best_usage = len(self.key_usage[i])
                best_key = i
        
        if best_key is not None:
            self.key_usage[best_key].append(time.time())
            return best_key, self.clients[best_key]
        
        # All keys are in cooldown - wait for the earliest one to become available
        if not self.key_cooldown_until:
            # No keys in cooldown dict but none available - rate limit exceeded
            raise RuntimeError("NO_KEYS_AVAILABLE: All API keys exhausted (rate limit)")
        
        earliest_cooldown = min(self.key_cooldown_until.values())
        wait_time = max(0, earliest_cooldown - current_time + 1)
        
        # Cap wait time to prevent infinite waits
        max_cooldown_wait = 180  # 3 minutes max
        if wait_time > max_cooldown_wait:
            raise RuntimeError(f"NO_KEYS_AVAILABLE: All keys in cooldown for {wait_time:.0f}s (exceeds max wait of {max_cooldown_wait}s)")
        
        log_progress(f"All keys in cooldown, waiting {wait_time:.0f}s for earliest to expire...", 0)
        time.sleep(wait_time)
        
        # After waiting, find the key that just became available
        for i in range(len(self.api_keys)):
            if i in self.key_cooldown_until and time.time() >= self.key_cooldown_until[i]:
                del self.key_cooldown_until[i]
            
            if self._can_use_key(i):
                self.key_usage[i].append(time.time())
                return i, self.clients[i]
        
        # If still no key available after wait, raise explicit error
        raise RuntimeError("NO_KEYS_AVAILABLE: All API keys still in cooldown after wait")


# ============================================================================
# ElevenLabs Dubber - Using Native Dubbing API
# ============================================================================

class ElevenLabsDubber:
    """Uses ElevenLabs native dubbing API for high-quality dubbing"""
    
    # ElevenLabs Dubbing API officially supports 29+ languages (as of 2025)
    # Source: https://elevenlabs.io/dubbing-studio
    SUPPORTED_LANGUAGES = {
        'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
        'it': 'Italian', 'pt': 'Portuguese', 'pl': 'Polish', 'nl': 'Dutch',
        'tr': 'Turkish', 'ru': 'Russian', 'uk': 'Ukrainian', 'ko': 'Korean',
        'zh': 'Chinese', 'ja': 'Japanese', 'hi': 'Hindi', 'ar': 'Arabic',
        'sv': 'Swedish', 'id': 'Indonesian', 'fil': 'Filipino', 'el': 'Greek',
        'cs': 'Czech', 'fi': 'Finnish', 'ro': 'Romanian', 'da': 'Danish',
        'bg': 'Bulgarian', 'ms': 'Malay', 'sk': 'Slovak', 'hr': 'Croatian',
        'ta': 'Tamil', 'hu': 'Hungarian', 'no': 'Norwegian', 'vi': 'Vietnamese',
    }
    
    def __init__(self, client: ElevenLabs, config: Dict):
        self.client = client
        self.config = config
    
    def dub_audio(
        self,
        audio_path: str,
        source_language: str,
        target_language: str,
        output_path: str,
        num_speakers: int = 0,
        chunk_id: int = 0,
        total_chunks: int = 1,
        retry_count: int = 0,
        max_retries: int = 3
    ) -> Dict:
        """Dub audio using ElevenLabs native dubbing API with robust error handling"""
        try:
            audio_duration = get_media_duration(audio_path)
            # Use config timeout (default 1 hour) for large chunks
            max_wait = self.config.get('max_wait_time', 3600)
            poll_interval = self.config.get('poll_interval', 10)
            
            log_progress(f"Dubbing chunk {chunk_id+1}/{total_chunks} (timeout: {max_wait}s, attempt: {retry_count+1}/{max_retries})...", 
                        20 + int((chunk_id / total_chunks) * 60))
            
            # Create dubbing project using ElevenLabs SDK
            try:
                with open(audio_path, 'rb') as audio_file:
                    # Create tuple with proper MIME type for MP3
                    file_tuple = (
                        Path(audio_path).name,  # filename
                        audio_file,              # file object
                        'audio/mpeg'             # MIME type for MP3
                    )
                    
                # Create dubbing with voice settings
                # Note: dubbing_studio=False allows direct download without manual approval
                dubbing_params = {
                    'file': file_tuple,
                    'target_lang': target_language,
                    'source_lang': source_language if source_language != 'auto' else None,
                    'num_speakers': num_speakers if num_speakers > 0 else 0,
                    'watermark': False,
                    'highest_resolution': True,
                    'drop_background_audio': False,
                }
                
                response = self.client.dubbing.create(**dubbing_params)
            except Exception as api_error:
                error_str = str(api_error).lower()
                # Check for rate limit or quota errors
                if any(x in error_str for x in ['rate limit', '429', 'too many requests', 'quota']):
                    if retry_count < max_retries:
                        log_progress(f"Rate limit hit, waiting 30s before retry...", 0)
                        time.sleep(30)
                        return self.dub_audio(
                            audio_path, source_language, target_language, output_path,
                            num_speakers, chunk_id, total_chunks, retry_count + 1, max_retries
                        )
                    return {"success": False, "error": f"Rate limit exceeded after {max_retries} retries", "rate_limited": True}
                raise
            
            dubbing_id = response.dubbing_id
            log_progress(f"Chunk {chunk_id+1}: Dubbing project created, ID: {dubbing_id[:20]}...", 
                        20 + int((chunk_id / total_chunks) * 60))
            
            start_wait = time.time()
            poll_error_count = 0
            max_poll_errors = 10  # Max consecutive poll errors before failing
            last_status_change_time = time.time()
            last_status = None
            max_no_progress_time = 600  # 10 minutes without status change = fail
            
            while True:
                if time.time() - start_wait > max_wait:
                    return {"success": False, "error": f"Dubbing timed out after {max_wait}s"}
                
                try:
                    # Get dubbing status using ElevenLabs SDK
                    metadata = self.client.dubbing.get(dubbing_id=dubbing_id)
                    current_status = metadata.status
                    poll_error_count = 0  # Reset on successful poll
                    
                    # Track status changes to detect no-progress hangs
                    if current_status != last_status:
                        last_status = current_status
                        last_status_change_time = time.time()
                    elif time.time() - last_status_change_time > max_no_progress_time:
                        return {"success": False, "error": f"Dubbing stuck in '{current_status}' for {max_no_progress_time}s", "stalled": True}
                    
                    elapsed = int(time.time() - start_wait)
                    log_progress(f"Chunk {chunk_id+1}: Status = {current_status} ({elapsed}s)", 
                                20 + int((chunk_id / total_chunks) * 60))
                    
                    if current_status == "dubbed":
                        # Download the dubbed audio file
                        dubbed_file = self.client.dubbing.audio.get(
                            dubbing_id=dubbing_id,
                            language_code=target_language
                        )
                        
                        with open(output_path, 'wb') as f:
                            for audio_chunk in dubbed_file:
                                if isinstance(audio_chunk, bytes):
                                    f.write(audio_chunk)
                                else:
                                    f.write(bytes(audio_chunk))
                        
                        log_progress(f"Chunk {chunk_id+1}/{total_chunks} dubbed successfully", 
                                    20 + int(((chunk_id + 1) / total_chunks) * 60))
                        return {"success": True, "output_path": output_path, "dubbing_id": dubbing_id}
                    
                    elif current_status == "dubbing":
                        # Still processing
                        time.sleep(poll_interval)
                    
                    elif current_status == "failed":
                        error_msg = getattr(metadata, 'error_message', 'Unknown error')
                        return {"success": False, "error": f"Dubbing failed: {error_msg}"}
                    
                    else:
                        # Unknown status (transcribing, translating, etc.)
                        time.sleep(poll_interval)
                    
                except Exception as poll_error:
                    poll_error_count += 1
                    error_str = str(poll_error).lower()
                    
                    # Check for rate limit errors during polling/download
                    if any(x in error_str for x in ['rate limit', '429', 'too many requests', 'quota']):
                        log_progress(f"Rate limit during poll/download", 0)
                        return {"success": False, "error": f"Rate limit during status check: {poll_error}", "rate_limited": True}
                    
                    # Fail after too many consecutive poll errors
                    if poll_error_count >= max_poll_errors:
                        return {"success": False, "error": f"Too many poll errors ({poll_error_count}): {poll_error}"}
                    
                    log_progress(f"Poll error {poll_error_count}/{max_poll_errors}: {str(poll_error)[:50]}", 
                                20 + int((chunk_id / total_chunks) * 60))
                    time.sleep(poll_interval)
            
        except Exception as e:
            error_str = str(e).lower()
            # Check for rate limit errors in outer exception handler
            if any(x in error_str for x in ['rate limit', '429', 'too many requests', 'quota']):
                return {"success": False, "error": f"Rate limit error: {e}", "rate_limited": True}
            return {"success": False, "error": str(e)}


# ============================================================================
# Main Pipeline - Audio-First Approach
# ============================================================================

class SimpleDubbingPipeline:
    """Industry-best dubbing pipeline using audio-first processing with caching"""
    
    def __init__(self, config: Optional[Dict] = None, organization_id: Optional[int] = None, use_cache: bool = False):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.api_key_manager = APIKeyManager(self.config['requests_per_minute'])
        self.metrics = ProcessingMetrics()
        self.organization_id = organization_id
        self.use_cache = use_cache
        self.cache = DubbingCache(organization_id) if use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0
        # Voice settings (set per-job in process_video)
        self.use_voice_library = False
        self.voice_preset = "default"
    
    def process_video(
        self,
        input_file: str,
        source_language: str,
        target_language: str,
        output_dir: str = "uploads/processed/dubbing",
        num_speakers: int = 0,
        use_voice_library: bool = False,
        voice_preset: str = "default",
        movie_mode: bool = True
    ) -> Dict:
        """Process video with audio-first approach for reliable concatenation
        
        Args:
            input_file: Path to input video/audio file
            source_language: Source language code (e.g., 'en', 'es', 'auto')
            target_language: Target language code for dubbing
            output_dir: Directory for output files
            num_speakers: Number of speakers (0 = auto-detect, or specify exact count)
            use_voice_library: Use professional voice library for consistent quality
            voice_preset: Voice preset to use
            movie_mode: Enable movie-optimized settings for better multi-speaker handling (default: True)
        """
        
        # Store voice settings for use in dubbing calls
        self.use_voice_library = use_voice_library
        self.voice_preset = voice_preset
        
        # Movie mode: Optimize settings for movie/film content with many speakers
        # ElevenLabs auto-detect (num_speakers=0) often struggles with movies
        # Setting an upper bound helps the model better handle many characters
        if movie_mode and num_speakers == 0:
            num_speakers = 20  # Upper bound for movie speaker detection
            log_progress("Movie mode enabled: Using optimized speaker detection (up to 20 speakers)...", 5)
        
        if use_voice_library:
            log_progress("Using professional voice library for consistent quality...", 5)
        else:
            log_progress("Starting industry-best dubbing pipeline...", 5)
        
        # Pre-flight checks
        if not os.path.exists(input_file):
            return {"success": False, "error": f"Input file not found: {input_file}"}
        
        file_size = get_file_size(input_file)
        
        # Check disk space before processing
        disk_ok, disk_msg = check_disk_space(file_size)
        log_progress(disk_msg, 6)
        if not disk_ok:
            return {"success": False, "error": disk_msg}
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        duration = get_media_duration(input_file)
        if duration <= 0:
            return {"success": False, "error": "Could not determine video duration"}
        
        log_progress(f"Video: {duration:.1f}s, {file_size/1_000_000:.0f}MB", 8)
        
        # Check if chunk mode is enabled
        chunk_mode = USER_CONFIG.get("chunk_mode", False)
        chunk_duration = self.config.get('chunk_duration', 30)
        
        if chunk_mode and duration > chunk_duration:
            # Process video in chunks for better lipsync
            log_progress(f"Chunk mode: splitting into {chunk_duration}s segments for better sync", 9)
            return self._process_chunked_video(
                input_file, source_language, target_language, output_path,
                num_speakers, duration, chunk_duration
            )
        elif duration < 2700:  # Less than 45 minutes - process directly
            return self._process_short_video(
                input_file, source_language, target_language, output_path, num_speakers,
                use_voice_library, voice_preset, movie_mode
            )
        else:
            # Only chunk videos over 45 minutes (ElevenLabs limit)
            log_progress(f"Video is {duration/60:.1f} min - using audio chunking", 9)
            return self._process_long_video(
                input_file, source_language, target_language, output_path, 
                num_speakers, duration, use_voice_library, voice_preset, movie_mode
            )
    
    def _process_short_video(
        self, input_file: str, source_lang: str, target_lang: str,
        output_path: Path, num_speakers: int, use_voice_library: bool = False,
        voice_preset: str = "default", movie_mode: bool = True
    ) -> Dict:
        """
        Process short video using direct video dubbing for best tempo matching.
        
        INDUSTRY-BEST APPROACH:
        - Send original video directly to ElevenLabs (preserves visual timing cues)
        - ElevenLabs uses Fixed Generations by default (speech adjusts to match original timing)
        - This ensures perfect tempo matching with source content
        """
        log_progress("Processing video with industry-best tempo matching...", 10)
        
        temp_dir = Path(tempfile.mkdtemp(prefix="dubbing_"))
        max_key_retries = 3
        
        try:
            # Check if input is video or audio
            input_ext = Path(input_file).suffix.lower()
            is_video = input_ext in ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']
            
            if is_video:
                # BEST APPROACH: Send video directly to ElevenLabs for optimal tempo matching
                log_progress("Sending video directly to ElevenLabs for optimal timing...", 15)
                source_path = input_file
                mime_type = {
                    '.mp4': 'video/mp4',
                    '.mov': 'video/quicktime', 
                    '.avi': 'video/x-msvideo',
                    '.mkv': 'video/x-matroska',
                    '.webm': 'video/webm',
                    '.m4v': 'video/mp4'
                }.get(input_ext, 'video/mp4')
            else:
                # AUDIO-ONLY DUBBING: For unmixed vocal tracks
                # Perfect for pre-separated voice tracks without background music
                log_progress("Processing unmixed vocal audio track for dubbing...", 15)
                source_path = input_file
                mime_type = {
                    '.mp3': 'audio/mpeg',
                    '.wav': 'audio/wav',
                    '.m4a': 'audio/mp4',
                    '.aac': 'audio/aac',
                    '.flac': 'audio/flac',
                    '.ogg': 'audio/ogg',
                    '.wma': 'audio/x-ms-wma',
                    '.opus': 'audio/opus'
                }.get(input_ext, 'audio/mpeg')
            
            # Check cache using file fingerprint (if cache enabled)
            cached = None
            if self.use_cache and self.cache:
                cache_key = self.cache.compute_fingerprint(source_path)
                cached = self.cache.lookup(source_path, source_lang, target_lang, num_speakers)
            
            if cached:
                self.cache_hits += 1
                log_progress(f"Cache HIT! Saved ElevenLabs API call (hit #{cached['hit_count']})", 20)
                dubbed_path = temp_dir / "dubbed_output.mp4"
                shutil.copy2(cached['cached_file_path'], str(dubbed_path))
                
                # Copy to final output
                output_filename = f"dubbed_{Path(input_file).stem}_{target_lang}{input_ext}"
                final_output = output_path / output_filename
                shutil.copy2(str(dubbed_path), str(final_output))
                
                return {
                    "success": True,
                    "output_path": str(final_output),
                    "source_language": source_lang,
                    "target_language": target_lang,
                    "source_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(source_lang, source_lang),
                    "target_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(target_lang, target_lang),
                    "from_cache": True
                }
            
            self.cache_misses += 1
            log_progress("Starting ElevenLabs dubbing with optimal tempo settings...", 20)
            
            # Retry dubbing with different keys on rate limit
            result = None
            dubbed_path = temp_dir / "dubbed_output.mp4"
            
            for key_retry in range(max_key_retries):
                try:
                    key_index, client = self.api_key_manager.get_key_sync()
                except RuntimeError as e:
                    error_msg = str(e)
                    if "NO_KEYS_AVAILABLE" in error_msg:
                        return {"success": False, "error": error_msg, "no_keys_available": True}
                    raise
                
                # Use direct video dubbing for optimal tempo
                result = self._dub_video_direct(
                    client, source_path, source_lang, target_lang, 
                    str(dubbed_path), num_speakers, mime_type
                )
                
                if result.get('success'):
                    # Store in cache (if enabled)
                    if self.use_cache and self.cache:
                        original_duration = get_media_duration(source_path)
                        dubbed_duration = get_media_duration(str(dubbed_path))
                        self.cache.store(
                            source_path, source_lang, target_lang, num_speakers,
                            str(dubbed_path), result.get('dubbing_id'),
                            original_duration, dubbed_duration
                        )
                    break
                
                if result.get('rate_limited') and key_retry < max_key_retries - 1:
                    log_progress(f"Key {key_index + 1} rate limited, rotating...", 0)
                    self.api_key_manager.mark_key_failed(key_index)
                    time.sleep(5)
                    continue
                else:
                    return {"success": False, "error": result.get('error', 'Dubbing failed')}
            
            if not result or not result.get('success'):
                return {"success": False, "error": result.get('error', 'Dubbing failed') if result else 'Dubbing failed'}
            
            log_progress("Dubbing complete, verifying sync...", 88)
            
            # Time-stretch dubbed audio to match original video duration for perfect lipsync
            original_duration = get_media_duration(input_file)
            dubbed_audio_duration = get_media_duration(str(dubbed_path))
            
            if original_duration > 0 and dubbed_audio_duration > 0:
                duration_diff = abs(original_duration - dubbed_audio_duration)
                
                if duration_diff > 0.5:  # More than 0.5 seconds difference
                    log_progress(f"Duration mismatch: {dubbed_audio_duration:.1f}s vs {original_duration:.1f}s - applying time-stretch...", 89)
                    
                    stretched_path = temp_dir / "dubbed_stretched.mp3"
                    stretch_success, stretch_error = time_stretch_audio(str(dubbed_path), str(stretched_path), original_duration)
                    
                    if stretch_success:
                        os.replace(str(stretched_path), str(dubbed_path))
                        log_progress(f"Lipsync fixed: {dubbed_audio_duration:.1f}s -> {get_media_duration(str(dubbed_path)):.1f}s", 90)
                    else:
                        log_progress(f"Warning: Time-stretch failed: {stretch_error}", 90)
            
            log_progress("Syncing audio with video...", 90)
            
            # Final output path
            output_filename = f"dubbed_{Path(input_file).stem}_{target_lang}{input_ext}"
            final_output = output_path / output_filename
            
            if is_video:
                # MUX the time-corrected dubbed audio with the original video for perfect AV sync
                log_progress("Muxing dubbed audio with original video for AV sync...", 92)
                mux_success, mux_error = mux_audio_video(input_file, str(dubbed_path), str(final_output))
                if not mux_success:
                    return {"success": False, "error": f"Failed to sync audio with video: {mux_error}"}
                log_progress("AV sync complete!", 98)
            else:
                # Audio-only file - just copy the dubbed audio
                shutil.copy2(str(dubbed_path), str(final_output))
            
            log_progress("Industry-best dubbing complete!", 100)
            
            return {
                "success": True,
                "output_path": str(final_output),
                "source_language": source_lang,
                "target_language": target_lang,
                "source_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(source_lang, source_lang),
                "target_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(target_lang, target_lang),
            }
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _process_chunked_video(
        self, input_file: str, source_lang: str, target_lang: str,
        output_path: Path, num_speakers: int, total_duration: float,
        chunk_duration: float = 30
    ) -> Dict:
        """
        Process video by splitting into chunks, dubbing each, and stitching together.
        This approach often yields better lipsync for shorter segments.
        """
        log_progress(f"Splitting video into {chunk_duration}s chunks...", 10)
        
        temp_dir = Path(tempfile.mkdtemp(prefix="dubbing_chunked_"))
        
        try:
            # Calculate number of chunks (only count chunks >= 1 second)
            chunks_to_process = []
            current_time = 0.0
            while current_time < total_duration:
                actual_duration = min(chunk_duration, total_duration - current_time)
                if actual_duration >= 1.0:  # Only include chunks >= 1 second
                    chunks_to_process.append((current_time, actual_duration))
                current_time += chunk_duration
            
            num_chunks = len(chunks_to_process)
            log_progress(f"Will process {num_chunks} chunks", 12)
            
            dubbed_chunks = []
            failed_chunks = []
            
            for i, (start_time, actual_duration) in enumerate(chunks_to_process):
                
                chunk_num = i + 1
                progress_base = 15 + int((i / num_chunks) * 70)
                
                log_progress(f"Processing chunk {chunk_num}/{num_chunks} ({start_time:.1f}s - {start_time + actual_duration:.1f}s)...", progress_base)
                
                # Split video chunk
                chunk_video_path = temp_dir / f"chunk_{i:04d}.mp4"
                split_success, split_error = split_video_chunk(
                    input_file, str(chunk_video_path), start_time, actual_duration
                )
                
                if not split_success:
                    log_progress(f"Chunk {chunk_num}: Failed to split - {split_error}", progress_base)
                    failed_chunks.append(i)
                    continue
                
                # Verify chunk was created
                if not chunk_video_path.exists():
                    log_progress(f"Chunk {chunk_num}: Split file not found", progress_base)
                    failed_chunks.append(i)
                    continue
                
                # Dub this chunk
                dubbed_chunk_path = temp_dir / f"dubbed_chunk_{i:04d}.mp4"
                
                try:
                    key_index, client = self.api_key_manager.get_key_sync()
                except RuntimeError as e:
                    if "NO_KEYS_AVAILABLE" in str(e):
                        return {"success": False, "error": str(e), "no_keys_available": True}
                    raise
                
                # Send video chunk to ElevenLabs
                result = self._dub_video_direct(
                    client, str(chunk_video_path), source_lang, target_lang,
                    str(dubbed_chunk_path), num_speakers, 'video/mp4'
                )
                
                if result.get('success'):
                    # Get the dubbed audio and mux with original chunk for perfect sync
                    chunk_original_duration = get_media_duration(str(chunk_video_path))
                    chunk_dubbed_duration = get_media_duration(str(dubbed_chunk_path))
                    
                    # Time-stretch if needed
                    if chunk_original_duration > 0 and chunk_dubbed_duration > 0:
                        duration_diff = abs(chunk_original_duration - chunk_dubbed_duration)
                        if duration_diff > 0.3:
                            log_progress(f"Chunk {chunk_num}: Fixing sync ({chunk_dubbed_duration:.1f}s -> {chunk_original_duration:.1f}s)", progress_base)
                            
                            stretched_path = temp_dir / f"stretched_chunk_{i:04d}.mp3"
                            stretch_success, _ = time_stretch_audio(str(dubbed_chunk_path), str(stretched_path), chunk_original_duration)
                            
                            if stretch_success:
                                # Mux stretched audio with original chunk video
                                final_chunk_path = temp_dir / f"final_chunk_{i:04d}.mp4"
                                mux_success, mux_error = mux_audio_video(str(chunk_video_path), str(stretched_path), str(final_chunk_path))
                                
                                if mux_success:
                                    dubbed_chunks.append((i, str(final_chunk_path)))
                                    log_progress(f"Chunk {chunk_num}/{num_chunks}: Done (synced)", progress_base)
                                else:
                                    # Use dubbed chunk as-is
                                    dubbed_chunks.append((i, str(dubbed_chunk_path)))
                                    log_progress(f"Chunk {chunk_num}/{num_chunks}: Done (mux failed, using as-is)", progress_base)
                            else:
                                dubbed_chunks.append((i, str(dubbed_chunk_path)))
                                log_progress(f"Chunk {chunk_num}/{num_chunks}: Done (stretch failed)", progress_base)
                        else:
                            # Duration matches well, mux audio with original video
                            final_chunk_path = temp_dir / f"final_chunk_{i:04d}.mp4"
                            mux_success, _ = mux_audio_video(str(chunk_video_path), str(dubbed_chunk_path), str(final_chunk_path))
                            
                            if mux_success:
                                dubbed_chunks.append((i, str(final_chunk_path)))
                            else:
                                dubbed_chunks.append((i, str(dubbed_chunk_path)))
                            log_progress(f"Chunk {chunk_num}/{num_chunks}: Done", progress_base)
                    else:
                        dubbed_chunks.append((i, str(dubbed_chunk_path)))
                        log_progress(f"Chunk {chunk_num}/{num_chunks}: Done", progress_base)
                else:
                    log_progress(f"Chunk {chunk_num}: Dubbing failed - {result.get('error', 'Unknown')[:50]}", progress_base)
                    failed_chunks.append(i)
                
                # Small delay between chunks to avoid rate limiting
                if i < num_chunks - 1:
                    time.sleep(2)
            
            # Check if enough chunks succeeded
            if len(dubbed_chunks) < num_chunks * 0.9:
                return {
                    "success": False,
                    "error": f"Too many chunks failed: {len(failed_chunks)}/{num_chunks}"
                }
            
            # Sort chunks by index and get file paths
            dubbed_chunks.sort(key=lambda x: x[0])
            chunk_files = [path for _, path in dubbed_chunks]
            
            log_progress(f"Stitching {len(chunk_files)} dubbed chunks...", 88)
            
            # Concatenate all dubbed chunks
            output_filename = f"dubbed_{Path(input_file).stem}_{target_lang}.mp4"
            final_output = output_path / output_filename
            
            concat_success, concat_error = concatenate_video_files(chunk_files, str(final_output))
            
            if not concat_success:
                return {"success": False, "error": f"Failed to stitch chunks: {concat_error}"}
            
            log_progress("Chunked dubbing complete!", 100)
            
            return {
                "success": True,
                "output_path": str(final_output),
                "source_language": source_lang,
                "target_language": target_lang,
                "source_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(source_lang, source_lang),
                "target_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(target_lang, target_lang),
                "chunks_processed": len(dubbed_chunks),
                "chunks_failed": len(failed_chunks),
                "total_chunks": num_chunks
            }
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _dub_video_direct(
        self, client: ElevenLabs, source_path: str, source_lang: str, 
        target_lang: str, output_path: str, num_speakers: int, mime_type: str
    ) -> Dict:
        """
        Direct video dubbing with optimal tempo matching using HTTP API.
        """
        try:
            max_wait = self.config.get('max_wait_time', 7200)
            poll_interval = self.config.get('poll_interval', 10)
            
            log_progress("Uploading to ElevenLabs...", 25)
            
            # Use direct HTTP request to support model parameter
            api_key = os.environ.get('ELEVENLABS_API_KEY') or os.environ.get('ELEVENLABS_API_KEY_1')
            
            with open(source_path, 'rb') as media_file:
                files = {
                    'file': (Path(source_path).name, media_file, mime_type)
                }
                
                data = {
                    'target_lang': target_lang,
                    'num_speakers': str(num_speakers) if num_speakers > 0 else '0',
                    'watermark': 'false',
                    'highest_resolution': 'true',
                    'drop_background_audio': 'false',
                }
                
                if source_lang and source_lang != 'auto':
                    data['source_lang'] = source_lang
                
                headers = {
                    'xi-api-key': api_key
                }
                
                response = requests.post(
                    'https://api.elevenlabs.io/v1/dubbing',
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=300
                )
                
                if response.status_code != 200:
                    error_text = response.text[:200]
                    log_progress(f"API error {response.status_code}: {error_text}", 0)
                    return {"success": False, "error": f"API error {response.status_code}: {error_text}"}
                
                result = response.json()
            
            dubbing_id = result.get('dubbing_id')
            log_progress(f"Dubbing started, ID: {dubbing_id[:20]}...", 30)
            
            start_wait = time.time()
            last_status = None
            last_status_change = time.time()
            
            while True:
                if time.time() - start_wait > max_wait:
                    return {"success": False, "error": f"Dubbing timed out after {max_wait}s"}
                
                try:
                    # Poll status via HTTP
                    status_response = requests.get(
                        f'https://api.elevenlabs.io/v1/dubbing/{dubbing_id}',
                        headers={'xi-api-key': api_key},
                        timeout=30
                    )
                    
                    if status_response.status_code != 200:
                        raise Exception(f"Status check failed: {status_response.status_code}")
                    
                    metadata = status_response.json()
                    current_status = metadata.get('status')
                    
                    if current_status != last_status:
                        last_status = current_status
                        last_status_change = time.time()
                    elif time.time() - last_status_change > 600:
                        return {"success": False, "error": f"Dubbing stuck in '{current_status}'"}
                    
                    elapsed = int(time.time() - start_wait)
                    progress = min(30 + int((elapsed / max_wait) * 50), 80)
                    log_progress(f"Status: {current_status} ({elapsed}s elapsed)", progress)
                    
                    if current_status == "dubbed":
                        log_progress("Dubbing complete! Waiting 5s before download...", 85)
                        time.sleep(5)  # Wait for file to be ready
                        
                        log_progress("Downloading dubbed audio via HTTP...", 86)
                        
                        # Retry download up to 5 times with increasing delays
                        download_success = False
                        last_error = None
                        for download_attempt in range(5):
                            try:
                                # Download via HTTP
                                download_url = f'https://api.elevenlabs.io/v1/dubbing/{dubbing_id}/audio/{target_lang}'
                                download_response = requests.get(
                                    download_url,
                                    headers={'xi-api-key': api_key},
                                    stream=True,
                                    timeout=300
                                )
                                
                                if download_response.status_code != 200:
                                    raise Exception(f"Download failed: {download_response.status_code} - {download_response.text[:100]}")
                                
                                with open(output_path, 'wb') as f:
                                    bytes_written = 0
                                    for chunk in download_response.iter_content(chunk_size=8192):
                                        if chunk:
                                            f.write(chunk)
                                            bytes_written += len(chunk)
                                
                                # Verify file was actually downloaded
                                if bytes_written > 1000:  # Should be > 1KB for audio
                                    download_success = True
                                    log_progress(f"Downloaded {bytes_written / 1024:.1f}KB of dubbed audio", 87)
                                    break
                                else:
                                    log_progress(f"Download too small ({bytes_written} bytes), retrying...", 85)
                                    
                            except Exception as download_error:
                                last_error = download_error
                                log_progress(f"Download attempt {download_attempt + 1}/5 error: {str(download_error)[:200]}", 85)
                            
                            if download_attempt < 4:
                                wait_time = 10 * (download_attempt + 1)  # 10s, 20s, 30s, 40s
                                log_progress(f"Waiting {wait_time}s before retry...", 85)
                                time.sleep(wait_time)
                        
                        if not download_success:
                            return {"success": False, "error": f"Failed to download dubbed audio after 5 attempts. Last error: {str(last_error)[:200]}"}
                        
                        # Verify dubbed audio duration and time-stretch if needed for lipsync
                        dubbed_duration = get_media_duration(output_path)
                        source_duration = get_media_duration(source_path)
                        
                        if source_duration > 0 and dubbed_duration > 0:
                            duration_diff = abs(source_duration - dubbed_duration)
                            
                            # If duration mismatch is significant, time-stretch to fix lipsync
                            if duration_diff > 0.5:  # More than 0.5 seconds difference
                                log_progress(f"Duration mismatch: {dubbed_duration:.1f}s vs {source_duration:.1f}s (diff: {duration_diff:.1f}s) - applying time-stretch...", 0)
                                
                                # Time-stretch the dubbed audio to match source duration
                                output_dir = Path(output_path).parent
                                stretched_path = str(output_dir / f"stretched_{Path(output_path).stem}.mp3")
                                stretch_success, stretch_error = time_stretch_audio(output_path, stretched_path, source_duration)
                                
                                if stretch_success:
                                    # Replace original with stretched version
                                    os.replace(stretched_path, output_path)
                                    new_duration = get_media_duration(output_path)
                                    log_progress(f"Lipsync fixed: {dubbed_duration:.1f}s -> {new_duration:.1f}s", 0)
                                else:
                                    log_progress(f"Warning: Time-stretch failed: {stretch_error}", 0)
                                    if os.path.exists(stretched_path):
                                        os.remove(stretched_path)
                        
                        final_duration = get_media_duration(output_path)
                        log_progress(f"Dubbed audio ready (Duration: {final_duration:.1f}s)", 90)
                        return {"success": True, "output_path": output_path, "dubbing_id": dubbing_id}
                    
                    elif current_status == "failed":
                        error_msg = getattr(metadata, 'error_message', 'Unknown error')
                        return {"success": False, "error": f"Dubbing failed: {error_msg}"}
                    
                    time.sleep(poll_interval)
                    
                except Exception as poll_error:
                    error_str = str(poll_error).lower()
                    if any(x in error_str for x in ['rate limit', '429', 'quota']):
                        return {"success": False, "error": str(poll_error), "rate_limited": True}
                    log_progress(f"Poll error (will retry): {str(poll_error)[:100]}", 0)
                    time.sleep(poll_interval * 2)  # Wait longer on errors
            
        except Exception as e:
            error_str = str(e).lower()
            if any(x in error_str for x in ['rate limit', '429', 'quota']):
                return {"success": False, "error": str(e), "rate_limited": True}
            return {"success": False, "error": str(e)}
    
    def _process_long_video(
        self, input_file: str, source_lang: str, target_lang: str,
        output_path: Path, num_speakers: int, total_duration: float,
        use_voice_library: bool = False, voice_preset: str = "default",
        movie_mode: bool = True
    ) -> Dict:
        """Process long video with audio-first chunking"""
        log_progress("Processing long video with parallel chunking...", 10)
        
        temp_dir = Path(tempfile.mkdtemp(prefix="dubbing_"))
        
        try:
            # Step 1: Extract full audio from video (as MP3 to save disk space)
            log_progress("Extracting full audio...", 12)
            full_audio = temp_dir / "full_audio.mp3"
            extract_success, extract_error = extract_full_audio(input_file, str(full_audio))
            if not extract_success:
                return {"success": False, "error": f"Failed to extract audio: {extract_error}"}
            
            # Step 2: Create audio chunks
            log_progress("Creating audio chunks...", 15)
            chunks = self._create_audio_chunks(str(full_audio), temp_dir, total_duration)
            self.metrics.total_chunks = len(chunks)
            
            log_progress(f"Created {len(chunks)} chunks, starting sequential dubbing...", 18)
            
            # Step 3: Dub chunks SEQUENTIALLY to avoid ElevenLabs concurrent request limit
            # ElevenLabs limits concurrent dubbing requests to 5 per subscription (shared across all API keys)
            # Sequential processing is more reliable for large files
            
            for i, chunk in enumerate(chunks):
                try:
                    log_progress(f"Processing chunk {i+1}/{len(chunks)}...", 20 + int((i / len(chunks)) * 60))
                    
                    success = self._process_audio_chunk(chunk, source_lang, target_lang, num_speakers, len(chunks))
                    
                    if success:
                        chunk.status = "completed"
                        self.metrics.completed_chunks += 1
                    else:
                        chunk.status = "failed"
                        self.metrics.failed_chunks += 1
                    
                    progress = 20 + int(((i + 1) / len(chunks)) * 60)
                    log_progress(f"Chunk {i+1}/{len(chunks)} complete", progress)
                    
                    # Small delay between chunks to avoid rate limiting
                    if i < len(chunks) - 1:
                        time.sleep(2)
                    
                except Exception as e:
                    chunk.status = "failed"
                    chunk.error_message = str(e)
                    self.metrics.failed_chunks += 1
                    progress = 20 + int(((i + 1) / len(chunks)) * 60)
                    log_progress(f"Chunk {i+1} failed: {str(e)[:50]}", progress)
            
            # Step 4: Check if any chunk had no_keys_available - surface it
            no_keys_chunks = [c for c in chunks if hasattr(c, 'no_keys_available') and c.no_keys_available]
            if no_keys_chunks:
                return {
                    "success": False, 
                    "error": f"No API keys available for {len(no_keys_chunks)} chunks",
                    "no_keys_available": True
                }
            
            # Step 5: Check if enough chunks completed
            completed_chunks = [c for c in chunks if c.status == "completed" and c.trimmed_path]
            
            if len(completed_chunks) < len(chunks) * 0.9:
                errors = [c.error_message for c in chunks if c.error_message]
                return {
                    "success": False, 
                    "error": f"Too many chunks failed: {self.metrics.failed_chunks}/{len(chunks)}. Errors: {errors[:3]}"
                }
            
            # Step 5: Concatenate dubbed audio with AAC encoding for muxing
            log_progress("Concatenating dubbed audio...", 82)
            
            audio_files = [c.trimmed_path for c in sorted(completed_chunks, key=lambda x: x.chunk_id) if c.trimmed_path]
            final_audio = temp_dir / "final_dubbed_audio.aac"
            
            # Use re-encoding to AAC for consistent output format (required for MP4 muxing)
            concat_success, concat_error = concatenate_audio_files(audio_files, str(final_audio), use_stream_copy=False)
            if not concat_success:
                return {"success": False, "error": f"Failed to concatenate audio chunks: {concat_error}"}
            
            # Step 6: Mux with original video
            log_progress("Muxing final audio with video...", 90)
            
            input_ext = Path(input_file).suffix.lower() or '.mp4'
            output_filename = f"dubbed_{Path(input_file).stem}_{target_lang}{input_ext}"
            final_output = output_path / output_filename
            
            final_mux_success, final_mux_error = mux_audio_video(input_file, str(final_audio), str(final_output))
            if not final_mux_success:
                return {"success": False, "error": f"Failed to mux audio with video: {final_mux_error}"}
            
            log_progress("Dubbing complete!", 100)
            
            return {
                "success": True,
                "output_path": str(final_output),
                "source_language": source_lang,
                "target_language": target_lang,
                "source_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(source_lang, source_lang),
                "target_language_name": ElevenLabsDubber.SUPPORTED_LANGUAGES.get(target_lang, target_lang),
                "chunks_processed": len(completed_chunks),
                "total_chunks": len(chunks),
            }
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _create_audio_chunks(
        self, audio_path: str, temp_dir: Path, total_duration: float
    ) -> List[AudioChunk]:
        """Split audio into chunks with overlap"""
        chunk_duration = self.config['chunk_duration']
        overlap = self.config['chunk_overlap']
        
        chunks = []
        chunk_id = 0
        current_time = 0.0
        
        while current_time < total_duration:
            start_time = max(0, current_time - overlap) if chunk_id > 0 else 0
            end_time = min(total_duration, current_time + chunk_duration)
            duration = end_time - start_time
            
            chunk_dir = temp_dir / f"chunk_{chunk_id:04d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            
            chunk_audio_path = chunk_dir / f"chunk_{chunk_id:04d}.mp3"
            
            split_success, split_error = split_audio_chunk(audio_path, str(chunk_audio_path), start_time, duration)
            if split_success:
                chunk = AudioChunk(
                    chunk_id=chunk_id,
                    start_time=start_time,
                    end_time=end_time,
                    duration=duration,
                    audio_path=str(chunk_audio_path)
                )
                chunks.append(chunk)
            else:
                log_progress(f"Failed to split chunk {chunk_id}: {split_error}", 15)
            
            current_time += chunk_duration
            chunk_id += 1
        
        return chunks
    
    def _process_audio_chunk(
        self, chunk: AudioChunk, source_lang: str, target_lang: str, num_speakers: int, total_chunks: int = 1,
        key_retry_count: int = 0, max_key_retries: int = 3
    ) -> bool:
        """Process a single audio chunk: dub and trim overlap with key rotation on rate limit and caching"""
        try:
            chunk_dir = Path(chunk.audio_path).parent
            dubbed_path = chunk_dir / f"dubbed_{chunk.chunk_id:04d}.mp3"
            
            # Check cache for previously dubbed audio chunk (if cache enabled)
            cached = None
            if self.use_cache and self.cache:
                cached = self.cache.lookup(chunk.audio_path, source_lang, target_lang, num_speakers)
            
            if cached:
                # Cache hit - copy cached file to dubbed_path
                self.cache_hits += 1
                log_progress(f"Chunk {chunk.chunk_id + 1}: Cache HIT! Reusing cached dubbed audio (hit #{cached['hit_count']})", 0)
                shutil.copy2(cached['cached_file_path'], str(dubbed_path))
                chunk.dubbed_path = str(dubbed_path)
                chunk.dubbing_id = cached.get('dubbing_id')
            else:
                # Cache miss - proceed with dubbing
                self.cache_misses += 1
                
                try:
                    key_index, client = self.api_key_manager.get_key_sync()
                except RuntimeError as e:
                    error_msg = str(e)
                    if "NO_KEYS_AVAILABLE" in error_msg:
                        chunk.error_message = error_msg
                        chunk.no_keys_available = True
                        return False
                    raise
                
                chunk.api_key_index = key_index
                
                dubber = ElevenLabsDubber(client, self.config)
                
                result = dubber.dub_audio(
                    chunk.audio_path, source_lang, target_lang, str(dubbed_path), num_speakers,
                    chunk_id=chunk.chunk_id, total_chunks=total_chunks
                )
                
                if not result.get('success'):
                    # Check if rate limited - mark key as failed and retry with different key
                    if result.get('rate_limited') and key_retry_count < max_key_retries:
                        log_progress(f"Key {key_index + 1} rate limited, marking failed and rotating...", 0)
                        self.api_key_manager.mark_key_failed(key_index)
                        time.sleep(5)  # Brief delay before retrying with new key
                        return self._process_audio_chunk(
                            chunk, source_lang, target_lang, num_speakers, total_chunks,
                            key_retry_count + 1, max_key_retries
                        )
                    
                    chunk.error_message = result.get('error', 'Dubbing failed')
                    return False
                
                chunk.dubbed_path = str(dubbed_path)
                chunk.dubbing_id = result.get('dubbing_id')
                
                # Store in cache for future reuse (if cache enabled)
                if self.use_cache and self.cache:
                    original_duration = get_media_duration(chunk.audio_path)
                    dubbed_duration = get_media_duration(str(dubbed_path))
                    self.cache.store(
                        chunk.audio_path, source_lang, target_lang, num_speakers,
                        str(dubbed_path), result.get('dubbing_id'),
                        original_duration, dubbed_duration
                    )
            
            # Time-stretch chunk if needed for lipsync
            original_chunk_duration = get_media_duration(chunk.audio_path)
            dubbed_chunk_duration = get_media_duration(str(dubbed_path))
            
            if original_chunk_duration > 0 and dubbed_chunk_duration > 0:
                duration_diff = abs(original_chunk_duration - dubbed_chunk_duration)
                
                if duration_diff > 0.5:  # More than 0.5 seconds difference
                    log_progress(f"Chunk {chunk.chunk_id + 1}: Duration mismatch ({dubbed_chunk_duration:.1f}s vs {original_chunk_duration:.1f}s) - fixing...", 0)
                    
                    stretched_path = chunk_dir / f"stretched_{chunk.chunk_id:04d}.mp3"
                    stretch_success, stretch_error = time_stretch_audio(str(dubbed_path), str(stretched_path), original_chunk_duration)
                    
                    if stretch_success:
                        os.replace(str(stretched_path), str(dubbed_path))
                        log_progress(f"Chunk {chunk.chunk_id + 1}: Lipsync fixed -> {get_media_duration(str(dubbed_path)):.1f}s", 0)
                    else:
                        log_progress(f"Chunk {chunk.chunk_id + 1}: Time-stretch failed: {stretch_error}", 0)
                        if stretched_path.exists():
                            stretched_path.unlink()
            
            # Trim overlap from start (except for first chunk) and convert to WAV
            trimmed_path = chunk_dir / f"trimmed_{chunk.chunk_id:04d}.wav"
            overlap = self.config['chunk_overlap'] if chunk.chunk_id > 0 else 0
            
            trim_success, trim_error = trim_audio_start(str(dubbed_path), str(trimmed_path), overlap)
            if not trim_success:
                chunk.error_message = f"Failed to trim and normalize audio: {trim_error}"
                return False
            
            chunk.trimmed_path = str(trimmed_path)
            return True
            
        except Exception as e:
            chunk.error_message = str(e)
            return False


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    """Command line interface for dubbing - ALWAYS outputs valid JSON
    
    Settings are read from USER_CONFIG at the top of this file.
    CLI options (if provided) will override USER_CONFIG settings.
    """
    result = {"success": False, "error": "Unknown error"}
    
    try:
        if len(sys.argv) < 4:
            result = {
                "success": False,
                "error": "Usage: python dubbing.py <input_file> <source_lang> <target_lang> [options_json]"
            }
            print(json.dumps(result))
            sys.exit(1)
        
        input_file = sys.argv[1]
        source_language = sys.argv[2]
        target_language = sys.argv[3]
        
        # Parse CLI options (these override USER_CONFIG)
        cli_options = {}
        if len(sys.argv) > 4:
            try:
                cli_options = json.loads(sys.argv[4])
            except Exception as e:
                log_progress(f"Warning: Failed to parse options JSON: {e}", 0)
        
        # Merge: USER_CONFIG < cli_options (CLI overrides USER_CONFIG)
        options = {**USER_CONFIG, **cli_options}
        
        config = {
            **DEFAULT_CONFIG,
            "chunk_duration": options.get("chunk_duration", USER_CONFIG["chunk_duration"]),
            "max_concurrent": options.get("max_concurrent", 5),
            "chunk_overlap": options.get("chunk_overlap", USER_CONFIG["chunk_overlap"]),
            "max_wait_time": options.get("max_wait_time", USER_CONFIG["max_wait_time"]),
        }
        
        # Get organization_id for multi-tenant cache isolation
        organization_id = options.get("organization_id", USER_CONFIG["organization_id"])
        use_cache = options.get("use_cache", USER_CONFIG.get("use_cache", False))
        
        pipeline = SimpleDubbingPipeline(config, organization_id, use_cache)
        
        result = pipeline.process_video(
            input_file=input_file,
            source_language=source_language,
            target_language=target_language,
            output_dir=options.get("output_dir", USER_CONFIG["output_dir"]),
            num_speakers=options.get("num_speakers", USER_CONFIG["num_speakers"]),
            use_voice_library=options.get("use_voice_library", USER_CONFIG["use_voice_library"]),
            voice_preset=options.get("voice_preset", USER_CONFIG["voice_preset"]),
            movie_mode=options.get("movie_mode", USER_CONFIG["movie_mode"])
        )
        
        # Add cache statistics to result (if cache enabled)
        result["cache_hits"] = pipeline.cache_hits
        result["cache_misses"] = pipeline.cache_misses
        if pipeline.use_cache and pipeline.cache:
            result["cache_stats"] = pipeline.cache.get_cache_stats()
        else:
            result["cache_stats"] = {"enabled": False}
        
    except Exception as e:
        # Catch any unexpected exception and ensure valid JSON output
        result = {
            "success": False,
            "error": f"Unexpected error: {str(e)}",
            "exception_type": type(e).__name__
        }
        log_progress(f"Fatal error: {e}", 0)
    
    # ALWAYS output valid JSON
    print(json.dumps(result))
    sys.exit(0 if result.get("success") else 1)


if __name__ == "__main__":
    main()
