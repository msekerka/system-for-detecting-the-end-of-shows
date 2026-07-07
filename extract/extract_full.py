import os
# Suppress warning outputs from OpenCV and FFMPEG for a cleaner console
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "quiet"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import time
import shutil
import subprocess
import numpy as np
import pandas as pd
import cv2

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

# Global parameters for video extraction
K_FRAMES = 10           # Number of frames extracted from each sample
HIST_BINS = (4, 4)      # Resolution of the 2D HSV histogram (Hue, Saturation)

# Global parameters for audio extraction
AUDIO_SR = 16000        # Target sample rate for audio unification

PROGRESS_EVERY = 200    # Step for progress output to the console
ETA_WARMUP = 200        # Number of samples to stabilize the ETA estimate

MAX_PER_SPLIT = None

# Ratio of retained negative samples for handling dataset imbalance (1 = 100%)
TRAIN_FRACTION = 1
TEST_FRACTION = 1

def load_split_csv(path: str) -> pd.DataFrame:
    """Loads the dataset, verifies headers, and converts columns to required data types."""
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

def _hsv_hist16(frame: np.ndarray) -> np.ndarray:
    """Calculation of a 4x4 HSV histogram of a frame (conversion from BGR, normalization)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).flatten()
    s = float(hist.sum()) + 1e-7
    return (hist / s).astype(np.float32)

def extract_video_features(path: str, k: int = K_FRAMES) -> np.ndarray:
    """Extraction of visual features (k HSV histograms + k-1 motion values)."""
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        # If the video cannot be opened, returns a zero vector of the correct length
        return np.zeros(16 * k + (k - 1), dtype=np.float32)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    chosen = []
    # Even selection of K frames from the entire video
    if total_frames > 0:
        step = max(1, total_frames // k)
        read_count = 0
        while len(chosen) < k:
            ret, frame = cap.read()
            if not ret:
                break
            if read_count % step == 0:
                chosen.append(frame)
            read_count += 1
    
    cap.release()

    if len(chosen) == 0:
        return np.zeros(16 * k + (k - 1), dtype=np.float32)

    # Pad with the last known frame if the video is too short
    while len(chosen) < k:
        chosen.append(np.zeros_like(chosen[0]))

    chosen = chosen[:k]

    # Calculate HSV histograms for the selected frames
    hists = []
    for f in chosen:
        try:
            hists.append(_hsv_hist16(f))
        except Exception:
            hists.append(np.zeros(16, dtype=np.float32))

    # Calculate motion (difference in brightness intensities between adjacent frames)
    motion = []
    for i in range(1, len(chosen)):
        try:
            a = cv2.cvtColor(chosen[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            b = cv2.cvtColor(chosen[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
            motion.append(float(np.mean(np.abs(b - a)) / 255.0))
        except Exception:
            motion.append(0.0)

    # Concatenate histograms and motion vectors into a single visual feature vector
    feat = np.concatenate([np.concatenate(hists), np.array(motion, dtype=np.float32)], axis=0)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def _ffmpeg_available() -> bool:
    """Check FFMPEG availability for audio extraction."""
    return shutil.which("ffmpeg") is not None

def _read_audio_pcm(path: str, sr: int) -> np.ndarray:
    """Decode audio via system FFMPEG to a PCM buffer (mono, specified frequency)."""
    if not _ffmpeg_available():
        raise RuntimeError("ffmpeg not found in PATH")
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", path,
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        "-f", "s16le",
        "-"
    ]

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw = p.stdout.read() if p.stdout is not None else b""
    if p.stdout is not None:
        p.stdout.close()
    if p.stderr is not None:
        p.stderr.read()
        p.stderr.close()
    p.wait()

    if len(raw) < 2:
        return np.zeros(0, dtype=np.float32)

    # Convert byte stream to an array of numbers (normalized to range -1 to 1)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

def extract_audio_features(path: str, sr: int = AUDIO_SR) -> np.ndarray:
    """Extraction of 8 audio features in the time and frequency domains."""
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

    # Energy distribution in three defined bands
    e_total = float(mag.sum())
    e_low = band_energy(0, 300) / (e_total + 1e-12)
    e_mid = band_energy(300, 3000) / (e_total + 1e-12)
    e_high = band_energy(3000, 8000) / (e_total + 1e-12)

    # Overall amplitude statistics
    peak = float(np.max(np.abs(x)))
    mean_abs = float(np.mean(np.abs(x)))

    feat = np.array([rms, zcr, centroid, e_low, e_mid, e_high, peak, mean_abs], dtype=np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def extract_features(path: str) -> np.ndarray:
    """Multimodal fusion: Concatenation of video and audio features into a single resulting vector."""
    v = extract_video_features(path, k=K_FRAMES)
    a = extract_audio_features(path, sr=AUDIO_SR)
    return np.concatenate([v, a], axis=0).astype(np.float32)

def _fmt_seconds(s: float) -> str:
    """Formatting the display of ETA (estimated time of arrival)."""
    s = max(0.0, float(s))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    if h > 0:
        return f"{h}h {m}m {sec}s"
    if m > 0:
        return f"{m}m {sec}s"
    return f"{sec}s"

def featurize_csv(in_csv: str, out_npz: str, max_items: int | None = MAX_PER_SPLIT, neg_fraction: float = 1.0) -> None:
    """Main process: dataset downsampling, extraction of both modalities, and saving to an NPZ archive."""
    df = load_split_csv(in_csv)
    if max_items is not None:
        df = df.head(int(max_items)).copy()

    # Balance the dataset by reducing the majority (negative) class based on the given ratio
    if neg_fraction < 1.0:
        df_pos = df[df["label"] == 1]
        df_neg = df[df["label"] == 0]
        
        num_neg_to_keep = int(len(df_neg) * neg_fraction)
        
        df_neg_sampled = df_neg.sample(n=num_neg_to_keep, random_state=42)
        
        df = pd.concat([df_pos, df_neg_sampled]).sort_index()
        print(f"[{in_csv}] Downsampling applied: {len(df_pos)} pos, {len(df_neg_sampled)} neg (Total: {len(df)})")

    res_dir = "results"
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    out_path = os.path.join(res_dir, out_npz)

    ids = df["id"].to_numpy(dtype=np.int64)
    y = df["label"].to_numpy(dtype=np.int64)

    # Combined dimension (169 video features + 8 audio features)
    d_video = 16 * K_FRAMES + (K_FRAMES - 1)
    d_audio = 8
    d = d_video + d_audio

    # Initialize an empty matrix for the resulting features
    X = np.zeros((len(df), d), dtype=np.float32)

    paths = df["path"].tolist()
    t0 = time.time()

    # Loop to extract features from each file
    for i, p in enumerate(paths):
        X[i] = extract_features(p)

        done = i + 1
        # Continuous progress output and ETA calculation
        if done % PROGRESS_EVERY == 0 or done == len(paths):
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-9)
            
            pct = (done / len(paths)) * 100
            
            eta = "estimating..."
            if done >= ETA_WARMUP:
                remaining = (len(paths) - done) / max(rate, 1e-9)
                eta = _fmt_seconds(remaining)
            
            print(f"{in_csv}: {done}/{len(paths)} | {rate:.2f} items/s | ETA {eta} ({pct:.1f}%) | elapsed {_fmt_seconds(elapsed)}")

    # Compressed saving of matrices to .npz format
    np.savez_compressed(out_path, X=X, y=y, ids=ids)
    print(f"Saved {out_path} | X={X.shape} y={y.shape}")

def main():
    featurize_csv("train_fixed.csv", "train_features.npz", neg_fraction=TRAIN_FRACTION)
    featurize_csv("test_fixed.csv", "test_features.npz", neg_fraction=TEST_FRACTION)

if __name__ == "__main__":
    main()