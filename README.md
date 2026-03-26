# wake-word-ml

Custom wake word detection model for [Alfred](https://github.com/anagnole/Alfred) — trains a lightweight TC-ResNet8 neural network to detect "Hey Alfred" and exports it as a CoreML model for on-device inference on macOS.

## How it works

1. **Synthetic data generation** — Uses macOS TTS voices to create hundreds of "Hey Alfred" samples plus hard negatives ("Hey Albert", "Hey Alfredo", etc.) and general speech
2. **Your voice recordings** — Record yourself saying "Hey Alfred" 20+ times for personalized detection
3. **TC-ResNet8 model** — A 65K parameter temporal convolution residual network designed for keyword spotting, trained on MFCC features
4. **CoreML export** — Converts the trained PyTorch model to `.mlmodel` for native macOS/iOS inference

## Architecture

```
Input: 40-dim MFCC, ~100 time steps (1 second at 16kHz)

Conv1D(40 → 16, k=3) + BN + ReLU
ResBlock(16 → 24, k=9)
ResBlock(24 → 32, k=9)
ResBlock(32 → 48, k=9)
Global Average Pool → FC(48 → 2) → Softmax
```

- **Parameters:** 65,018 (~250KB CoreML model)
- **Inference:** <1ms per frame on Apple Silicon
- **CPU usage:** <2% at 12 inferences/second

## Quick start

```bash
# Create venv and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchaudio coremltools numpy soundfile

# Generate synthetic training data
./scripts/generate_synthetic.sh
./scripts/generate_negatives.sh

# Record your own voice (needs sox: brew install sox)
./scripts/record_voice.sh

# Train and export
python train.py

# Test accuracy
python test.py
```

## Output

After training, `output/HeyAlfred.mlmodel` is ready to drop into an Xcode project.

The model expects a `[1, 40, N]` MFCC tensor (40 mel-frequency cepstral coefficients, N time steps) and outputs `[1, 2]` class scores: `[not_wake_word, hey_alfred]`.

## Training data structure

```
data/
├── hey_alfred/          # Positive samples ("Hey Alfred")
│   ├── Albert_0.wav     # Synthetic TTS
│   ├── user_recording_1.wav  # Your voice
│   └── ...
├── hard_negative/       # Similar-sounding phrases
│   ├── Albert_neg_0.wav # "Hey Albert", "Hey Alfredo", etc.
│   └── ...
└── negative/            # General speech + silence
    ├── Albert_speech_0.wav
    ├── silence_1.wav
    └── ...
```

All audio: 16kHz, mono, 16-bit PCM WAV.

## Integration with Alfred

The Alfred macOS app uses `WakeWordDetector.swift` which:
1. Captures microphone audio via `AVAudioEngine` at 16kHz
2. Maintains a 1-second ring buffer
3. Every 80ms, extracts MFCC features using Accelerate/vDSP
4. Runs CoreML inference (~1ms)
5. Requires 3 consecutive detections above threshold to trigger (reduces false positives)
6. On detection: brings up the app window, starts speech recognition, sends to Claude

## Retraining

To improve the model:
- Record more samples of your voice in different environments
- Add ambient noise recordings to `data/negative/`
- Adjust `sensitivity` in the app (maps to detection threshold)

## License

MIT
