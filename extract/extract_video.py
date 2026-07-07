import os
# Suppress warning outputs from OpenCV and FFMPEG for a cleaner console
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "quiet"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import time
import numpy as np
import pandas as pd
import cv2

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

# Global extraction parameters
K_FRAMES = 10           # Number of frames extracted from each sample
HIST_BINS = (4, 4)      # Resolution of the 2D HSV histogram (Hue, Saturation)

PROGRESS_EVERY = 200    # Step for progress output to the console
ETA_WARMUP = 200        # Number of samples to stabilize the ETA estimate

MAX_PER_SPLIT = None

def load_split_csv(path: str) -> pd.DataFrame:
    """Loads CSV with data, verifies the presence of required columns and uniqueness of IDs."""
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
    """Converts a BGR frame to HSV and calculates a normalized 2D histogram."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).flatten()
    s = float(hist.sum()) + 1e-7
    return (hist / s).astype(np.float32)

def extract_video_features(path: str, k: int = K_FRAMES) -> np.ndarray:
    """
    Extracts k evenly spaced frames from the video. For each frame, 
    it calculates an HSV histogram and computes the amount of motion 
    (absolute difference of the luma component) between consecutive frames.
    """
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
            if not ret: break
            if read_count % step == 0: chosen.append(frame)
            read_count += 1
    cap.release()

    if len(chosen) == 0: return np.zeros(16 * k + (k - 1), dtype=np.float32)
    # Pad with the last known frame if the video is too short
    while len(chosen) < k: chosen.append(np.zeros_like(chosen[0]))
    chosen = chosen[:k]

    # Calculate HSV histograms for the selected frames
    hists = []
    for f in chosen:
        try: hists.append(_hsv_hist16(f))
        except Exception: hists.append(np.zeros(16, dtype=np.float32))

    # Calculate motion (intensity difference between adjacent frames)
    motion = []
    for i in range(1, len(chosen)):
        try:
            a = cv2.cvtColor(chosen[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            b = cv2.cvtColor(chosen[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
            motion.append(float(np.mean(np.abs(b - a)) / 255.0))
        except Exception: motion.append(0.0)

    # Concatenate histograms and motion vectors into a single feature vector
    feat = np.concatenate([np.concatenate(hists), np.array(motion, dtype=np.float32)], axis=0)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def _fmt_seconds(s: float) -> str:
    """Helper function to format seconds into a readable time (h m s)."""
    s = max(0.0, float(s))
    h, m, sec = int(s // 3600), int((s % 3600) // 60), int(s % 60)
    if h > 0: return f"{h}h {m}m {sec}s"
    if m > 0: return f"{m}m {sec}s"
    return f"{sec}s"

def featurize_csv(in_csv: str, out_npz: str, max_items: int | None = MAX_PER_SPLIT) -> None:
    """
    Main processing loop - iterates over all paths in the CSV, calls extraction,
    and saves the resulting feature matrix compressed as .npz.
    """
    df = load_split_csv(in_csv)
    if max_items is not None: df = df.head(int(max_items)).copy()

    res_dir = "results"
    if not os.path.exists(res_dir): os.makedirs(res_dir)
    out_path = os.path.join(res_dir, out_npz)

    ids, y = df["id"].to_numpy(dtype=np.int64), df["label"].to_numpy(dtype=np.int64)
    # Calculate the dimension of the resulting vector (16 bins * K frames + (K-1) differences)
    d = 16 * K_FRAMES + (K_FRAMES - 1)
    X = np.zeros((len(df), d), dtype=np.float32)

    paths = df["path"].tolist()
    t0 = time.time()

    for i, p in enumerate(paths):
        X[i] = extract_video_features(p)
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