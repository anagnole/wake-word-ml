"""
Test the trained wake word model against actual audio files.
Runs inference on positive and negative samples and reports accuracy.

Usage:
    source .venv/bin/activate
    python test.py
"""

import os
import sys
import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T

sys.stdout.reconfigure(line_buffering=True)

from train import TCResNet8, N_MFCC, N_FFT, HOP_LENGTH, N_MELS, SAMPLE_RATE, CLIP_DURATION, OUTPUT_DIR

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TARGET_LENGTH = int(CLIP_DURATION * SAMPLE_RATE)

# Load model
model = TCResNet8()
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), weights_only=True))
model.eval()

mfcc_transform = T.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=N_MFCC,
    melkwargs={"n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": N_MELS},
)

def load_and_predict(path):
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    waveform = torch.from_numpy(data).unsqueeze(0)

    if sr != SAMPLE_RATE:
        waveform = T.Resample(sr, SAMPLE_RATE)(waveform)

    if waveform.shape[1] < TARGET_LENGTH:
        waveform = torch.nn.functional.pad(waveform, (0, TARGET_LENGTH - waveform.shape[1]))
    else:
        waveform = waveform[:, :TARGET_LENGTH]

    mfcc = mfcc_transform(waveform)  # [1, n_mfcc, time]

    with torch.no_grad():
        logits = model(mfcc)
        probs = torch.softmax(logits, dim=1)
    return probs[0][1].item()  # probability of "hey_alfred"


def test_folder(folder, label, expected_positive):
    if not os.path.exists(folder):
        print(f"  Skipping {folder} (not found)")
        return 0, 0

    files = [f for f in os.listdir(folder) if f.endswith(".wav")]
    correct = 0
    total = len(files)

    print(f"\n{'='*60}")
    print(f"Testing: {label} ({total} files)")
    print(f"Expected: {'POSITIVE' if expected_positive else 'NEGATIVE'}")
    print(f"{'='*60}")

    for f in sorted(files):
        path = os.path.join(folder, f)
        score = load_and_predict(path)
        predicted_positive = score > 0.5
        is_correct = predicted_positive == expected_positive
        correct += int(is_correct)

        marker = "OK" if is_correct else "MISS" if expected_positive else "FALSE+"
        if not is_correct or "user_recording" in f:
            print(f"  [{marker}] {f}: {score:.4f}")

    acc = correct / total if total > 0 else 0
    print(f"\n  Accuracy: {correct}/{total} ({acc:.1%})")
    if expected_positive:
        print(f"  False negatives: {total - correct}")
    else:
        print(f"  False positives: {total - correct}")
    return correct, total


print("Wake Word Model Test")
print("=" * 60)

results = []
results.append(test_folder(os.path.join(DATA_DIR, "hey_alfred"), "Positive (Hey Alfred)", True))
results.append(test_folder(os.path.join(DATA_DIR, "hard_negative"), "Hard Negatives", False))
results.append(test_folder(os.path.join(DATA_DIR, "negative"), "General Negatives", False))

total_correct = sum(r[0] for r in results)
total_files = sum(r[1] for r in results)

print(f"\n{'='*60}")
print(f"OVERALL: {total_correct}/{total_files} ({total_correct/total_files:.1%})")
print(f"{'='*60}")
