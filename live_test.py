"""
Live wake word test — listens to your microphone and detects "Hey Alfred" in real-time.

Usage:
    source .venv/bin/activate
    python live_test.py

Say "Hey Alfred" and see if it detects it. Press Ctrl+C to stop.
"""

import sys
import numpy as np
import torch
import torchaudio.transforms as T

sys.stdout.reconfigure(line_buffering=True)

try:
    import sounddevice as sd
except ImportError:
    print("Installing sounddevice...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "sounddevice"])
    import sounddevice as sd

from train import TCResNet8, N_MFCC, N_FFT, HOP_LENGTH, N_MELS, SAMPLE_RATE, CLIP_DURATION, OUTPUT_DIR
import os

# Load model
model = TCResNet8()
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), weights_only=True))
model.eval()

mfcc_transform = T.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=N_MFCC,
    melkwargs={"n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": N_MELS},
)

TARGET_LENGTH = int(CLIP_DURATION * SAMPLE_RATE)

# Ring buffer — 1 second of audio
ring_buffer = np.zeros(TARGET_LENGTH, dtype=np.float32)
write_pos = 0
samples_since_inference = 0
consecutive_detections = 0
REQUIRED_CONSECUTIVE = 4
INFERENCE_STRIDE = 1280  # 80ms
THRESHOLD = 0.92

import time
last_detection_time = 0

def audio_callback(indata, frames, time_info, status):
    global ring_buffer, write_pos, samples_since_inference, consecutive_detections, last_detection_time

    if status:
        pass  # ignore overflow warnings

    audio = indata[:, 0]  # mono

    # Write to ring buffer
    for sample in audio:
        ring_buffer[write_pos % TARGET_LENGTH] = sample
        write_pos += 1

    samples_since_inference += frames

    if samples_since_inference >= INFERENCE_STRIDE:
        samples_since_inference = 0

        # Extract last 1 second
        start = max(0, write_pos - TARGET_LENGTH)
        snapshot = np.zeros(TARGET_LENGTH, dtype=np.float32)
        for i in range(TARGET_LENGTH):
            snapshot[i] = ring_buffer[(start + i) % TARGET_LENGTH]

        waveform = torch.from_numpy(snapshot).unsqueeze(0)
        mfcc = mfcc_transform(waveform)

        with torch.no_grad():
            logits = model(mfcc)
            probs = torch.softmax(logits, dim=1)
            score = probs[0][1].item()

        # Log scores above 0.3 so we can see what ambient noise looks like
        if score > 0.3:
            print(f"  score: {score:.4f} {'*' * int(score * 20)}")

        if score > THRESHOLD:
            consecutive_detections += 1
            if consecutive_detections >= REQUIRED_CONSECUTIVE:
                now = time.time()
                if now - last_detection_time > 2.0:  # 2s cooldown
                    last_detection_time = now
                    print(f"\n  >>> HEY ALFRED DETECTED! (score: {score:.4f}) <<<\n")
                consecutive_detections = 0
        else:
            consecutive_detections = 0


print("=" * 50)
print("  Wake Word Live Test")
print("  Say 'Hey Alfred' into your microphone")
print("  Press Ctrl+C to stop")
print("=" * 50)
print()

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=1280,
        callback=audio_callback,
    ):
        print("Listening...\n")
        while True:
            sd.sleep(100)
except KeyboardInterrupt:
    print("\nStopped.")
