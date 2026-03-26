#!/bin/bash
# Record ambient noise/silence from your mic for negative training data
# Just let it run — don't say "Hey Alfred"!

OUT_DIR="$(dirname "$0")/../data/negative"
mkdir -p "$OUT_DIR"

echo "=== Recording ambient noise ==="
echo "Stay QUIET. Don't say 'Hey Alfred'."
echo "Normal room sounds are fine (typing, fan, breathing, etc.)"
echo "Recording 60 clips of 2 seconds each..."
echo ""

for i in $(seq 1 60); do
    outfile="$OUT_DIR/ambient_${i}.wav"
    printf "\r  Recording %d/60..." "$i"
    rec -q -r 16000 -c 1 -b 16 "$outfile" trim 0 2.0 2>/dev/null
    if [ $? -ne 0 ]; then
        ffmpeg -f avfoundation -i ":0" -t 2 -ar 16000 -ac 1 -acodec pcm_s16le "$outfile" -y -loglevel quiet 2>/dev/null
    fi
done

echo ""
echo ""
echo "=== Now talk normally (NOT 'Hey Alfred') for 30 more clips ==="
echo "Say random things: read emails, count numbers, etc."
echo ""

for i in $(seq 1 30); do
    outfile="$OUT_DIR/speech_ambient_${i}.wav"
    printf "\r  Recording %d/30..." "$i"
    rec -q -r 16000 -c 1 -b 16 "$outfile" trim 0 2.0 2>/dev/null
    if [ $? -ne 0 ]; then
        ffmpeg -f avfoundation -i ":0" -t 2 -ar 16000 -ac 1 -acodec pcm_s16le "$outfile" -y -loglevel quiet 2>/dev/null
    fi
done

echo ""
echo "Done! Recorded 90 real-world negative samples."
echo "Now re-run: python train.py && python live_test.py"
