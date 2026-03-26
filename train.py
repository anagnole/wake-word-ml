"""
Wake Word ML — Train a TC-ResNet8 model to detect "Hey Alfred"
Outputs a CoreML model for use in the Alfred macOS app.

Usage:
    cd wake-word-ml
    source .venv/bin/activate
    python train.py
"""

import os
import sys
import random
import numpy as np

# Force unbuffered output so progress is visible
sys.stdout.reconfigure(line_buffering=True)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio.transforms as T
import soundfile as sf
import coremltools as ct

# ── Config ──────────────────────────────────────────────────────────

SAMPLE_RATE = 16000
CLIP_DURATION = 1.0  # seconds
N_MFCC = 40
N_FFT = 480          # 30ms window at 16kHz
HOP_LENGTH = 160     # 10ms stride → 98 time steps per 1s clip
N_MELS = 40
NUM_CLASSES = 2
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.001
DEVICE = "cpu"  # MPS doesn't help much for this tiny model and causes memory issues

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")

# ── TC-ResNet8 Model ────────────────────────────────────────────────

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=9):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1),
            nn.BatchNorm1d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class TCResNet8(nn.Module):
    """TC-ResNet8 for keyword spotting. ~66K parameters."""
    def __init__(self, n_mfcc=40, num_classes=2):
        super().__init__()
        self.conv0 = nn.Conv1d(n_mfcc, 16, 3, padding=1)
        self.bn0 = nn.BatchNorm1d(16)
        self.block1 = ResBlock(16, 24)
        self.block2 = ResBlock(24, 32)
        self.block3 = ResBlock(32, 48)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(48, num_classes)

    def forward(self, x):
        # x: [batch, n_mfcc, time_steps]
        x = F.relu(self.bn0(self.conv0(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# ── Dataset ─────────────────────────────────────────────────────────

class WakeWordDataset(Dataset):
    def __init__(self, files_and_labels, augment=False):
        self.samples = files_and_labels  # list of (path, label)
        self.augment = augment
        self.mfcc_transform = T.MFCC(
            sample_rate=SAMPLE_RATE,
            n_mfcc=N_MFCC,
            melkwargs={"n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": N_MELS},
        )
        self.target_length = int(CLIP_DURATION * SAMPLE_RATE)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        data, sr = sf.read(path, dtype="float32")
        # Convert to torch tensor [channels, samples]
        if data.ndim == 1:
            waveform = torch.from_numpy(data).unsqueeze(0)
        else:
            waveform = torch.from_numpy(data.T)

        # Resample if needed
        if sr != SAMPLE_RATE:
            waveform = T.Resample(sr, SAMPLE_RATE)(waveform)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Pad or trim to target length
        if waveform.shape[1] < self.target_length:
            pad = self.target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad))
        else:
            waveform = waveform[:, :self.target_length]

        # Augmentations
        if self.augment:
            waveform = self._augment(waveform)

        # Extract MFCC
        mfcc = self.mfcc_transform(waveform).squeeze(0)  # [n_mfcc, time_steps]
        return mfcc, label

    def _augment(self, waveform):
        # Time shift (+/- 100ms)
        if random.random() < 0.5:
            shift = random.randint(-1600, 1600)
            waveform = torch.roll(waveform, shift, dims=1)

        # Volume perturbation
        if random.random() < 0.5:
            gain = random.uniform(0.7, 1.3)
            waveform = waveform * gain

        # Add Gaussian noise
        if random.random() < 0.5:
            snr = random.uniform(10, 30)
            noise = torch.randn_like(waveform)
            signal_power = waveform.pow(2).mean()
            noise_power = noise.pow(2).mean()
            scale = (signal_power / (noise_power * 10 ** (snr / 10))).sqrt()
            waveform = waveform + noise * scale

        return waveform


# ── Data Loading ────────────────────────────────────────────────────

def load_dataset():
    samples = []

    # Positive: only user recordings
    pos_dir = os.path.join(DATA_DIR, "hey_alfred")
    if os.path.exists(pos_dir):
        for f in os.listdir(pos_dir):
            if f.endswith(".wav") and f.startswith("user_recording"):
                samples.append((os.path.join(pos_dir, f), 1))

    # Negative: hard_negative + negative
    for neg_name in ["hard_negative", "negative"]:
        neg_dir = os.path.join(DATA_DIR, neg_name)
        if os.path.exists(neg_dir):
            for f in os.listdir(neg_dir):
                if f.endswith(".wav"):
                    samples.append((os.path.join(neg_dir, f), 0))

    random.shuffle(samples)

    # Count
    n_pos = sum(1 for _, l in samples if l == 1)
    n_neg = sum(1 for _, l in samples if l == 0)
    print(f"Dataset: {n_pos} positive, {n_neg} negative ({len(samples)} total)")

    random.shuffle(samples)

    # Split 85/15
    split = int(len(samples) * 0.85)
    train = samples[:split]
    val = samples[split:]
    print(f"Train: {len(train)}, Val: {len(val)}")
    return train, val


# ── Training ────────────────────────────────────────────────────────

def train():
    train_data, val_data = load_dataset()

    train_ds = WakeWordDataset(train_data, augment=True)
    val_ds = WakeWordDataset(val_data, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = TCResNet8(n_mfcc=N_MFCC, num_classes=NUM_CLASSES).to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # Weight classes inversely proportional to frequency
    n_pos = sum(1 for _, l in train_data if l == 1)
    n_neg = sum(1 for _, l in train_data if l == 0)
    weight = torch.tensor([1.0, 2.0])
    print(f"Class weights: neg=1.0, pos={weight[1]:.1f}")
    criterion = nn.CrossEntropyLoss(weight=weight)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for mfcc, labels in train_loader:
            mfcc, labels = mfcc.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(mfcc)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        val_tp = val_fp = val_fn = val_tn = 0

        with torch.no_grad():
            for mfcc, labels in val_loader:
                mfcc, labels = mfcc.to(DEVICE), labels.to(DEVICE)
                preds = model(mfcc).argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                val_tp += ((preds == 1) & (labels == 1)).sum().item()
                val_fp += ((preds == 1) & (labels == 0)).sum().item()
                val_fn += ((preds == 0) & (labels == 1)).sum().item()
                val_tn += ((preds == 0) & (labels == 0)).sum().item()

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        precision = val_tp / (val_tp + val_fp) if (val_tp + val_fp) > 0 else 0
        recall = val_tp / (val_tp + val_fn) if (val_tp + val_fn) > 0 else 0

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
                  f"loss={train_loss/train_total:.4f} train_acc={train_acc:.3f} | "
                  f"val_acc={val_acc:.3f} prec={precision:.3f} recall={recall:.3f} | "
                  f"TP={val_tp} FP={val_fp} FN={val_fn} TN={val_tn}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))

    print(f"\nBest validation accuracy: {best_val_acc:.3f}")

    # Load best model for export
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), weights_only=True))
    return model


# ── CoreML Export ───────────────────────────────────────────────────

def export_coreml(model):
    model.eval()
    model = model.to("cpu")

    # Example input: [1, 40, 98] (batch, n_mfcc, time_steps)
    n_time_steps = int(CLIP_DURATION * SAMPLE_RATE / HOP_LENGTH) + 1
    example = torch.randn(1, N_MFCC, n_time_steps)

    traced = torch.jit.trace(model, example)

    # Use neuralnetwork backend — mlprogram requires native BlobWriter
    # which isn't available on Python 3.14
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mfcc", shape=example.shape)],
        outputs=[ct.TensorType(name="scores")],
        convert_to="neuralnetwork",
    )

    # Add metadata
    mlmodel.author = "Alfred Wake Word ML"
    mlmodel.short_description = "Detects 'Hey Alfred' wake word from MFCC features"
    mlmodel.input_description["mfcc"] = "40-dim MFCC features, 98 time steps (1 second of audio)"
    mlmodel.output_description["scores"] = "Class scores: [not_wake_word, hey_alfred]"

    out_path = os.path.join(OUTPUT_DIR, "HeyAlfred.mlmodel")
    mlmodel.save(out_path)
    print(f"CoreML model saved to: {out_path}")

    return out_path


# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Wake Word ML — Training TC-ResNet8 for 'Hey Alfred'")
    print("=" * 60)
    model = train()
    print("\n" + "=" * 60)
    print("Exporting to CoreML...")
    print("=" * 60)
    export_coreml(model)
    print("\nDone! Copy output/HeyAlfred.mlpackage to your Xcode project.")
