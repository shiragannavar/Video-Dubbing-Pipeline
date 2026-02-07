#!/bin/bash
#
# Batch Video Dubbing Script
# Processes all videos in input/ folder in parallel
#
# Usage:
#   ./batch_dub.sh <source_lang> <target_lang> [max_parallel]
#
# Example:
#   ./batch_dub.sh hi en 4
#

set -e

# Check arguments
if [ $# -lt 2 ]; then
    echo "Usage: $0 <source_lang> <target_lang> [max_parallel]"
    echo "Example: $0 hi en 4"
    exit 1
fi

SOURCE_LANG=$1
TARGET_LANG=$2
MAX_PARALLEL=${3:-4}  # Default to 4 parallel jobs

# Check for API key
if [ -z "$ELEVENLABS_API_KEY" ]; then
    echo "Error: ELEVENLABS_API_KEY environment variable is not set"
    echo "Run: export ELEVENLABS_API_KEY='your_api_key'"
    exit 1
fi

# Check input directory
INPUT_DIR="input"
if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: input/ directory not found"
    exit 1
fi

# Find video files
VIDEO_FILES=$(find "$INPUT_DIR" -type f \( -name "*.mp4" -o -name "*.mkv" -o -name "*.avi" -o -name "*.mov" \) 2>/dev/null)

if [ -z "$VIDEO_FILES" ]; then
    echo "No video files found in $INPUT_DIR/"
    exit 1
fi

# Count videos
VIDEO_COUNT=$(echo "$VIDEO_FILES" | wc -l | tr -d ' ')
echo "Found $VIDEO_COUNT video(s) to process"
echo "Source: $SOURCE_LANG -> Target: $TARGET_LANG"
echo "Max parallel jobs: $MAX_PARALLEL"
echo "---"

# Create logs directory
mkdir -p logs

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Process videos in parallel with job control
job_count=0
pids=()

for video in $VIDEO_FILES; do
    filename=$(basename "$video")
    logfile="logs/dub_${filename%.*}.log"
    
    echo "Starting: $filename"
    
    # Run dubbing in background
    python dubbing.py "$video" "$SOURCE_LANG" "$TARGET_LANG" > "$logfile" 2>&1 &
    pids+=($!)
    ((job_count++))
    
    # Wait if max parallel reached
    if [ $job_count -ge $MAX_PARALLEL ]; then
        # Wait for any job to finish
        wait -n 2>/dev/null || true
        ((job_count--))
    fi
done

# Wait for all remaining jobs
echo "---"
echo "Waiting for all jobs to complete..."
wait

echo "---"
echo "All done! Check output/ for dubbed videos"
echo "Logs saved in logs/"
