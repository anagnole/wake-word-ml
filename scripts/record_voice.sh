#!/bin/bash
# Record your own "Hey Alfred" samples
# Press Enter to start each recording, Ctrl+C when done with all recordings

OUT_DIR="$(dirname "$0")/../data/hey_alfred"
mkdir -p "$OUT_DIR"

echo "=== Record your own 'Hey Alfred' samples ==="
echo "We'll record 20 samples of you saying 'Hey Alfred'."
echo "Each recording is 2 seconds. Vary your tone, speed, and distance."
echo ""
echo "Tips:"
echo "  - Say it naturally, like you would to get someone's attention"
echo "  - Try different distances from the mic (near, arm's length, across room)"
echo "  - Try whispering, normal voice, and slightly louder"
echo "  - Try 'Hey Alfred', 'Hey, Alfred', 'Hey Alfred!'"
echo ""

# Start from next available number
existing=$(ls "$OUT_DIR"/user_recording_*.wav 2>/dev/null | wc -l | tr -d ' ')
count=$((existing + 1))
total=$((count + 19))

while [ $count -le $total ]; do
  echo "[$count/$total] Press Enter to start recording (2 seconds)..."
  read -r

  outfile="$OUT_DIR/user_recording_${count}.wav"

  # Record 2 seconds of audio at 16kHz mono
  rec -q -r 16000 -c 1 -b 16 "$outfile" trim 0 2.0 2>/dev/null

  if [ $? -ne 0 ]; then
    # Fallback to ffmpeg if sox/rec not available
    ffmpeg -f avfoundation -i ":0" -t 2 -ar 16000 -ac 1 -acodec pcm_s16le "$outfile" -y -loglevel quiet 2>/dev/null
  fi

  if [ -f "$outfile" ]; then
    echo "  Saved: $outfile"
    count=$((count + 1))
  else
    echo "  Recording failed. Make sure sox or ffmpeg is installed:"
    echo "    brew install sox    # recommended"
    echo "    brew install ffmpeg # alternative"
    exit 1
  fi
done

echo ""
echo "=== Done! Recorded $((count - 1)) samples ==="
echo "Files saved to: $OUT_DIR"
