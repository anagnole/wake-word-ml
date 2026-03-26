#!/bin/bash
# Record yourself saying "hey" in NON-Alfred contexts
# These teach the model that "hey" alone ≠ "Hey Alfred"

OUT_DIR="$(dirname "$0")/../data/hard_negative"
mkdir -p "$OUT_DIR"

PHRASES=(
  "Hey"
  "Hey there"
  "Hey Siri"
  "Hey what's up"
  "Hey buddy"
  "Hey man"
  "Hey how are you"
  "Hey Google"
  "Hey listen"
  "Hey wait"
  "Hey Albert"
  "Hey Alfredo"
  "Alfred"
  "Hey can you help"
  "Hey come here"
)

echo "=== Record 'hey' hard negatives ==="
echo "Say each phrase naturally. 2 seconds per clip."
echo ""

existing=$(ls "$OUT_DIR"/user_hey_neg_*.wav 2>/dev/null | wc -l | tr -d ' ')
count=$((existing + 1))
for phrase in "${PHRASES[@]}"; do
  echo "[$count/${#PHRASES[@]}] Say: \"$phrase\" — Press Enter to record"
  read -r
  outfile="$OUT_DIR/user_hey_neg_${count}.wav"
  rec -q -r 16000 -c 1 -b 16 "$outfile" trim 0 2.0 2>/dev/null
  if [ $? -ne 0 ]; then
    ffmpeg -f avfoundation -i ":0" -t 2 -ar 16000 -ac 1 -acodec pcm_s16le "$outfile" -y -loglevel quiet 2>/dev/null
  fi
  echo "  Saved."
  count=$((count + 1))
done

echo ""
echo "Done! Now retrain: python train.py && python live_test.py"
