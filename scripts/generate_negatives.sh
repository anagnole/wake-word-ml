#!/bin/bash
# Generate general negative samples — random speech that is NOT "Hey Alfred"

OUT_DIR="$(dirname "$0")/../data/negative"
mkdir -p "$OUT_DIR"

VOICES=(Albert Daniel Eddy Flo Fred Karen Kathy Moira Ralph Samantha Tom)

# Random phrases that might occur in normal conversation
PHRASES=(
  "Hello there"
  "Good morning"
  "How are you doing today"
  "What time is it"
  "Can you help me"
  "I need to check my email"
  "The weather looks nice"
  "Let me think about that"
  "Sure thing"
  "No problem"
  "Open the browser"
  "Play some music"
  "Turn off the lights"
  "Set a timer"
  "What's the news"
  "Tell me a joke"
  "Hey Siri"
  "OK Google"
  "Alexa"
  "Hey there"
  "Goodbye"
  "Thank you"
  "I'll be right back"
  "Where did I put my keys"
  "That sounds great"
  "I don't think so"
  "Maybe later"
  "Let's get started"
  "All right"
  "One more thing"
)

echo "=== Generating general negative samples ==="
count=0
for voice in "${VOICES[@]}"; do
  for phrase in "${PHRASES[@]}"; do
    if say -v "$voice" "" 2>/dev/null; then
      outfile="$OUT_DIR/${voice}_speech_${count}.aiff"
      say -v "$voice" "$phrase" -o "$outfile" 2>/dev/null
      if [ -f "$outfile" ]; then
        wavfile="$OUT_DIR/${voice}_speech_${count}.wav"
        afconvert -f WAVE -d LEI16@16000 -c 1 "$outfile" "$wavfile" 2>/dev/null
        rm "$outfile"
        count=$((count + 1))
      fi
    fi
  done
done

# Generate some silence/noise samples
echo "=== Generating silence samples ==="
for i in $(seq 1 20); do
  # 2 seconds of silence at 16kHz
  python3 -c "
import struct, os
samples = [0] * 32000  # 2 seconds at 16kHz
with open('$OUT_DIR/silence_${i}.wav', 'wb') as f:
    # WAV header
    data_size = len(samples) * 2
    f.write(b'RIFF')
    f.write(struct.pack('<I', 36 + data_size))
    f.write(b'WAVEfmt ')
    f.write(struct.pack('<IHHIIHH', 16, 1, 1, 16000, 32000, 2, 16))
    f.write(b'data')
    f.write(struct.pack('<I', data_size))
    f.write(struct.pack('<' + 'h' * len(samples), *samples))
" 2>/dev/null
  count=$((count + 1))
done

echo "Generated $count negative samples in $OUT_DIR"
