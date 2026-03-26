#!/bin/bash
# Generate synthetic "Hey Alfred" samples using macOS TTS voices
# Also generates hard negatives (similar-sounding phrases)

OUT_POS="$(dirname "$0")/../data/hey_alfred"
OUT_NEG="$(dirname "$0")/../data/hard_negative"
mkdir -p "$OUT_POS" "$OUT_NEG"

# All usable English voices (skip novelty voices like Bells, Boing, etc.)
VOICES=(
  Albert Aman Daniel Eddy Flo Fred
  Grandma Grandpa Junior Karen Kathy
  Moira Ralph Reed Rishi Samantha
  Sandy Shelley Tessa Tom Zoe
)

# Positive samples — the wake word with variations
PHRASES=(
  "Hey Alfred"
  "Hey, Alfred"
  "Hey Alfred!"
  "hey alfred"
)

# Hard negatives — similar sounding phrases
HARD_NEGS=(
  "Hey Albert"
  "Hey Alford"
  "Hey Alfredo"
  "Hey Alfred oh"
  "Hey Howard"
  "Hey Elford"
  "Hey old friend"
  "Half red"
  "Hey"
  "Alfred"
)

echo "=== Generating positive samples ==="
count=0
for voice in "${VOICES[@]}"; do
  for phrase in "${PHRASES[@]}"; do
    # Check if voice exists
    if say -v "$voice" "" 2>/dev/null; then
      outfile="$OUT_POS/${voice}_${count}.aiff"
      say -v "$voice" "$phrase" -o "$outfile" 2>/dev/null
      if [ -f "$outfile" ]; then
        # Convert to 16kHz mono WAV
        wavfile="$OUT_POS/${voice}_${count}.wav"
        afconvert -f WAVE -d LEI16@16000 -c 1 "$outfile" "$wavfile" 2>/dev/null
        rm "$outfile"
        count=$((count + 1))
      fi
    fi
  done
done
echo "Generated $count positive samples"

echo "=== Generating hard negative samples ==="
neg_count=0
for voice in "${VOICES[@]}"; do
  for phrase in "${HARD_NEGS[@]}"; do
    if say -v "$voice" "" 2>/dev/null; then
      outfile="$OUT_NEG/${voice}_neg_${neg_count}.aiff"
      say -v "$voice" "$phrase" -o "$outfile" 2>/dev/null
      if [ -f "$outfile" ]; then
        wavfile="$OUT_NEG/${voice}_neg_${neg_count}.wav"
        afconvert -f WAVE -d LEI16@16000 -c 1 "$outfile" "$wavfile" 2>/dev/null
        rm "$outfile"
        neg_count=$((neg_count + 1))
      fi
    fi
  done
done
echo "Generated $neg_count hard negative samples"

echo "=== Done ==="
echo "Positive: $OUT_POS ($count files)"
echo "Hard negative: $OUT_NEG ($neg_count files)"
echo ""
echo "Next: record your own voice with ./scripts/record_voice.sh"
