import os
import time
import shutil
import subprocess
import numpy as np
import pandas as pd

AUDIO_SR = 16000    # Target sample rate for audio unification

PROGRESS_EVERY = 200
ETA_WARMUP = 200

MAX_PER_SPLIT = None

def load_split_csv(path: str) -> pd.DataFrame:
    """Loads and validates the input CSV file with metadata."""
    df = pd.read_csv(path)
    need = {"id", "path", "label"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{path} missing columns: {miss}")
    df["id"] = df["id"].astype(int)
    df["label"] = df["label"].astype(int)
    df["path"] = df["path"].astype(str)
    if df["id"].duplicated().any():
        raise ValueError(f"{path} has duplicated ids")
    return df

def _ffmpeg_available() -> bool:
    """Verifies if FFMPEG is installed and available in the system."""
    return shutil.which("ffmpeg") is not None

def _read_audio_pcm(path: str, sr: int) -> np.ndarray:
    """
    Uses a system FFMPEG call to extract the audio track from the file,
    converts it to mono and the desired sample rate (PCM 16-bit).
    """
    if not _ffmpeg_available():
        raise RuntimeError("ffmpeg not found in PATH")

    cmd = [
        "ffmpeg", "-v", "error", "-i", path, "-vn",
        "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-"
    ]

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw = p.stdout.read() if p.stdout is not None else b""
    if p.stdout is not None: p.stdout.close()
    if p.stderr is not None: p.stderr.read(); p.stderr.close()
    p.wait()

    if len(raw) < 2:
        return np.zeros(0, dtype=np.float32)

    # Convert byte stream to an array of numbers (normalized to range -1 to 1)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

def extract_audio_features(path: str, sr: int = AUDIO_SR) -> np.ndarray:
    """
    Calculates 8 basic acoustic features:
    RMS energy, Zero-Crossing Rate (ZCR), spectral centroid, 
    energy in 3 frequency bands, peak amplitude, and mean amplitude.
    """
    try:
        x = _read_audio_pcm(path, sr=sr)
    except Exception:
        return np.zeros(8, dtype=np.float32)

    if x.size < sr // 2:
        return np.zeros(8, dtype=np.float32)

    # Calculation of time-domain features (RMS energy and Zero-Crossing Rate)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    zcr = float(np.mean((x[:-1] * x[1:]) < 0.0)) if x.size > 1 else 0.0
    
    # Conversion to the frequency domain using RFFT with a Hanning window
    n = x.size
    xw = x[:n]
    w = np.hanning(n).astype(np.float32)
    X = np.fft.rfft(xw * w)
    mag = np.abs(X).astype(np.float32) + 1e-12
    freqs = np.fft.rfftfreq(n, d=1.0 / sr).astype(np.float32)

    # Spectral centroid (center of mass of the frequency spectrum)
    centroid = float((freqs * mag).sum() / mag.sum())

    # Function to calculate energy in a specific frequency range
    def band_energy(f_lo, f_hi):
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(mag[m].sum())

    e_total = float(mag.sum())
    e_low = band_energy(0, 300) / (e_total + 1e-12)
    e_mid = band_energy(300, 3000) / (e_total + 1e-12)
    e_high = band_energy(3000, 8000) / (e_total + 1e-12)

    # Overall amplitude statistics
    peak = float(np.max(np.abs(x)))
    mean_abs = float(np.mean(np.abs(x)))

    feat = np.array([rms, zcr, centroid, e_low, e_mid, e_high, peak, mean_abs], dtype=np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def _fmt_seconds(s: float) -> str:
    """Formats seconds into a readable format for ETA output."""
    s = max(0.0, float(s))
    h, m, sec = int(s // 3600), int((s % 3600) // 60), int(s % 60)
    if h > 0: return f"{h}h {m}m {sec}s"
    if m > 0: return f"{m}m {sec}s"
    return f"{sec}s"

def featurize_csv(in_csv: str, out_npz: str, max_items: int | None = MAX_PER_SPLIT) -> None:
    """Main loop for bulk extraction and saving of audio features to .npz."""
    df = load_split_csv(in_csv)
    if max_items is not None: df = df.head(int(max_items)).copy()

    res_dir = "results"
    if not os.path.exists(res_dir): os.makedirs(res_dir)
    out_path = os.path.join(res_dir, out_npz)

    ids, y = df["id"].to_numpy(dtype=np.int64), df["label"].to_numpy(dtype=np.int64)
    d = 8  # Dimension of audio features
    X = np.zeros((len(df), d), dtype=np.float32)

    paths = df["path"].tolist()
    t0 = time.time()

    for i, p in enumerate(paths):
        X[i] = extract_audio_features(p)
        done = i + 1
        if done % PROGRESS_EVERY == 0 or done == len(paths):
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-9)
            eta = _fmt_seconds((len(paths) - done) / rate) if done >= ETA_WARMUP else "estimating..."
            print(f"{in_csv}: {done}/{len(paths)} | {rate:.2f} items/s | ETA {eta} | elapsed {_fmt_seconds(elapsed)}")

    np.savez_compressed(out_path, X=X, y=y, ids=ids)
    print(f"Saved {out_path} | X={X.shape} y={y.shape}")

def main():
    featurize_csv("train_fixed.csv", "train_features.npz")
    featurize_csv("test_fixed.csv", "test_features.npz")

if __name__ == "__main__":
    main()