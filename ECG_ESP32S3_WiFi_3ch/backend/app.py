"""
ECG Live Viewer & Dataset Recorder - Backend (Wi-Fi version)
============================================================
Flask + Flask-SocketIO server that:
  1. Finds the ESP32-S3 on the Wi-Fi network and connects to it (TCP, port 3333).
  2. Decodes the frames (1-3 channels, with a sample counter), repairs any
     dropped frames, converts ADC codes to volts and streams them live to the
     web UI over a WebSocket (plus heart-rate from channel 1).
  3. While recording, keeps the raw signal and, when you press Stop, converts
     it into a CSV in the SAME FORMAT AS ptbxl_3lead.csv:

        ecg_id,label,II_0,V1_0,V5_0,II_1,V1_1,V5_1, ... ,II_999,V1_999,V5_999

     one row per 10-second segment, 100 Hz, 3 leads interleaved, values in mV.
  4. Runs the trained TFLite model on a rolling live window and sends a
     Telegram alert when an arrhythmia class is predicted reliably.

Run:
    python app.py        then open http://localhost:5000
"""

import array
import csv
import os
import time
import threading
import joblib
import tensorflow as tf
from pathlib import Path
from collections import deque
from datetime import datetime

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Telegram configuration (credentials are stored in backend/.env)
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_TEST_ON_START = os.getenv("TELEGRAM_TEST_ON_START", "false").lower() == "true"

print("Telegram token loaded:", bool(TELEGRAM_BOT_TOKEN))
print("Telegram chat ID loaded:", bool(TELEGRAM_CHAT_ID))


def send_telegram_alert(message: str) -> bool:
    """Send a Telegram message. Returns True only when Telegram accepts it."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Telegram] Not sent: bot token or chat ID is missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            print("[Telegram] API rejected message:", result.get("description", "Unknown error"))
            return False
        print("[Telegram] Notification sent successfully.")
        return True
    except requests.RequestException as exc:
        # Avoid printing the URL because it contains the secret bot token.
        print(f"[Telegram] Notification failed: {exc}")
        return False

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import (butter, filtfilt, find_peaks, iirnotch, resample_poly,
                          sosfilt, sosfilt_zi, sosfiltfilt, tf2sos)

from flask import Flask, jsonify, render_template, send_from_directory, request
from flask_socketio import SocketIO

import qrs_gate
from qrs_gate import QrsGate
from wifi_reader import WiFiReader, get_local_ip, get_all_local_ips, scan_networks, MDNS_NAME
# ---------------------------------------------------------------------------
# ECG model loading
# ---------------------------------------------------------------------------
MODEL_PATH = BACKEND_DIR / "model" / "ptbxl_3lead_int8_v2.tflite"
LABEL_ENCODER_PATH = BACKEND_DIR / "model" / "label_encoder.joblib"

interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

label_encoder = joblib.load(LABEL_ENCODER_PATH)
CLASS_NAMES = [str(label) for label in label_encoder.classes_]

print("[ECG Model] Loaded successfully!")
print("[ECG Model] Input shape:", input_details["shape"])
print("[ECG Model] Input type:", input_details["dtype"])
print("[ECG Model] Number of classes:", len(CLASS_NAMES))
print("[ECG Model] Class names:", CLASS_NAMES)

# Serialize access to the TFLite interpreter (safe if requests arrive concurrently).
model_lock = threading.Lock()


def predict_ecg_segments(raw: np.ndarray):
    """
    Experimental offline inference on a completed recording.
    Uses raw sensor volts, skips the initial settling period, filters and resamples
    500 Hz -> 100 Hz, then makes 10-second windows. QRS-only masking is deliberately
    NOT applied to model input.

    IMPORTANT: this preprocessing must be confirmed against the exact PTB-XL
    training pipeline and the physical lead wiring before clinical interpretation.
    """
    if raw.ndim != 2 or raw.shape[1] != 3:
        return [], ["Prediction skipped: model requires exactly 3 channels (II, V1, V5)."]

    x = raw[int(SKIP_SECONDS * SAMPLE_RATE_HZ):]
    if len(x) < SAMPLE_RATE_HZ:
        return [], ["Prediction skipped: recording is too short after the settling period."]

    nyq = SAMPLE_RATE_HZ / 2.0
    bp = butter(2, [BANDPASS_HZ[0] / nyq, BANDPASS_HZ[1] / nyq],
                btype="bandpass", output="sos")
    nb, na = iirnotch(float(settings["mains_hz"]), 30.0, fs=SAMPLE_RATE_HZ)
    notch = tf2sos(nb, na)

    channels = []
    for c in range(3):
        volts = x[:, c].astype(np.float64)
        # Convert sensor voltage to mV and remove channel DC offset.
        mv = (volts - np.median(volts)) * 1000.0 / AMP_GAIN
        filtered = sosfiltfilt(bp, mv)
        filtered = sosfiltfilt(notch, filtered)
        channels.append(resample_poly(filtered, TARGET_FS, SAMPLE_RATE_HZ))

    n = min(map(len, channels))
    usable = (n // SEGMENT_SAMPLES) * SEGMENT_SAMPLES
    if usable == 0:
        return [], ["Prediction skipped: no complete 10-second window is available."]

    signal = np.stack(
        [ch[:usable].reshape(-1, SEGMENT_SAMPLES) for ch in channels], axis=-1
    )  # (windows, 1000, 3)

    predictions = []
    for window_index, window in enumerate(signal):
        # Training pipeline used per-window, per-lead Z-score normalization.
        mean = window.mean(axis=0, keepdims=True)
        std = window.std(axis=0, keepdims=True)
        normalized = (window - mean) / np.maximum(std, 1e-6)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        model_input = normalized[np.newaxis, ...].astype(np.float32)

        if input_details["dtype"] == np.int8:
            scale, zero_point = input_details["quantization"]
            if not scale:
                return [], ["Prediction failed: model input quantization scale is zero."]
            model_input = np.clip(
                np.round(model_input / scale + zero_point), -128, 127
            ).astype(np.int8)
        elif input_details["dtype"] == np.uint8:
            scale, zero_point = input_details["quantization"]
            if not scale:
                return [], ["Prediction failed: model input quantization scale is zero."]
            model_input = np.clip(
                np.round(model_input / scale + zero_point), 0, 255
            ).astype(np.uint8)
        else:
            model_input = model_input.astype(input_details["dtype"])

        with model_lock:
            interpreter.set_tensor(input_details["index"], model_input)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details["index"])[0]

        if np.issubdtype(output.dtype, np.integer):
            out_scale, out_zero = output_details["quantization"]
            scores = (output.astype(np.float32) - out_zero) * out_scale
        else:
            scores = output.astype(np.float32)

        # Handle either probability output or logits/scores.
        if np.all(scores >= 0) and np.isclose(float(scores.sum()), 1.0, atol=0.05):
            probabilities = scores / max(float(scores.sum()), 1e-12)
        else:
            shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            probabilities = exp_scores / max(float(exp_scores.sum()), 1e-12)

        class_index = int(np.argmax(probabilities))
        predictions.append({
            "window": window_index + 1,
            "start_seconds": round(SKIP_SECONDS + window_index * SEGMENT_SECONDS, 1),
            "predicted_class": CLASS_NAMES[class_index],
            # Model scores are experimental and are not calibrated clinical confidence.
            "score_percent": round(float(probabilities[class_index]) * 100.0, 1),
        })

    return predictions, []


def signal_quality_ok(volts: np.ndarray):
    """Cheap sanity check on raw sensor volts (samples, channels) before the model sees them.
    Loose electrodes / lead-off / saturation produce noise that classifiers often read as
    arrhythmia, so such windows are skipped instead of being predicted.
    Returns (ok, reason)."""
    for c in range(volts.shape[1]):
        x = volts[:, c]
        if float(np.mean((x < 0.01) | (x > VREF - 0.01))) > 0.01:
            return False, f"CH{c + 1} ({LEAD_NAMES[c]}) is clipping at 0 V / 3.3 V - check electrode contact."
        if float(np.std(x)) < 0.001:
            return False, f"CH{c + 1} ({LEAD_NAMES[c]}) is flat - lead off or no signal."
    return True, ""

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ADC_MAX_VALUE = 4095      # 12-bit ADC
VREF = 3.3                # ESP32-S3 ADC reference voltage (with 11dB attenuation, ~0-3.3V)
ESP32_HOST = ""           # IP of the ESP32-S3 ("" = find it automatically; can also be typed in the web page)
WIFI_PORT = 3333          # TCP port the ESP32-S3 listens on (TCP_PORT in the .ino sketch)
SAMPLE_RATE_HZ = 500      # must match SAMPLE_RATE in the .ino sketch
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)
ID_COUNTER_FILE = os.path.join(DATA_DIR, ".next_ecg_id")

# ---------------------------------------------------------------------------
# Dataset (PTB-XL style) CSV configuration
# ---------------------------------------------------------------------------
LEAD_NAMES = ["II", "V1", "V5"]   # channel 1 -> II, channel 2 -> V1, channel 3 -> V5
TARGET_FS = 100                   # PTB-XL low-rate version: 100 Hz
SEGMENT_SECONDS = 10              # 10 s per row -> 1000 samples per lead
SEGMENT_SAMPLES = TARGET_FS * SEGMENT_SECONDS
SKIP_SECONDS = 2.0                # discard the first seconds (electrode / filter settling)
AMP_GAIN = 1000.0                 # gain of the Heart BioAmp Candy: mV at the body = volts*1000/AMP_GAIN.
                                  # Check this against your sensor's datasheet.
MAINS_HZ = 50.0                   # 50 Hz (India/EU), set 60.0 for the US (also switchable in the UI)
BANDPASS_HZ = (0.5, 40.0)         # ECG band kept in the dataset
SAVE_RAW = True                   # also keep the raw 500 Hz volts of every recording
MAX_FILL_SAMPLES = 5000           # largest dropped-frame gap that is repaired by interpolation

LABELS = [
    "normal_sinus", "atrial_fibrillation", "premature_ventricular_contraction",
    "incomplete_rbbb", "intraventricular_conduction_delay", "complete_lbbb",
    "complete_rbbb", "first_degree_avb", "paced_rhythm", "sinus_tachycardia",
    "sinus_bradycardia", "sinus_arrhythmia", "other/unlabeled", "wpw",
    "incomplete_lbbb", "supraventricular_arrhythmia", "premature_atrial_contraction",
    "atrial_flutter", "second_degree_avb", "paroxysmal_svt",
]

# ---------------------------------------------------------------------------
# Live display filter (real-time, causal) - what you see on the ECG screen
# ---------------------------------------------------------------------------
LIVE_HP_HZ = 0.5          # removes baseline wander / DC offset
LIVE_LP_HZ = 40.0         # removes muscle (EMG) and high-frequency noise
LIVE_DESPIKE = 5          # median over 5 samples removes ADC spikes (4 ms delay)
CHUNK_FRAMES = 10         # the screen is updated every 10 samples = 20 ms
QRS_ONLY_LIVE = True      # live screen: P and T waves are drawn as a straight line, only the QRS complex is shown
QRS_ONLY_DATASET = True   # dataset CSV: same - P and T waves = 0.0 (the raw_*.csv file is never changed)
                          # (window size / detection: see qrs_gate.py)
settings = {"live_filter": True, "mains_hz": MAINS_HZ, "lp_hz": LIVE_LP_HZ, "qrs_only": QRS_ONLY_LIVE}

# ---------------------------------------------------------------------------
# Heart-rate configuration (live display, channel 1)
# ---------------------------------------------------------------------------
HR_BUFFER_SECONDS = 10        # rolling window used for filtering + R-peak detection
HR_BUFFER_SIZE = SAMPLE_RATE_HZ * HR_BUFFER_SECONDS
HR_UPDATE_INTERVAL = 0.2      # seconds between heart-rate recalculations
HR_MIN_SAMPLES = SAMPLE_RATE_HZ * 2  # need at least 2s of real data before trying
HR_MOVING_AVG_WINDOW = 5      # smooths the BPM readout
HR_PEAK_COUNT = 10            # number of recent R-peaks used per BPM calculation

_nyquist = 0.5 * SAMPLE_RATE_HZ
_FILTER_B, _FILTER_A = butter(4, 20.0 / _nyquist, btype="low")

app = Flask(__name__)
app.config["SECRET_KEY"] = "ecg-secret"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
state = {
    "esp_ip": None,
    "recording": False,
    "raw_file": None,
    "raw_writer": None,
    "raw_path": None,
    "raw": array.array("f"),   # interleaved volts: [ch1, ch2, ..., ch1, ch2, ...]
    "n_ch": 0,
    "sample_count": 0,
    "label": LABELS[0],
    "start_id": None,
    "last_idx": None,
    "last_volts": None,
    "repaired": 0,             # samples rebuilt by interpolation in this recording
    "discontinuities": 0,      # gaps too big to repair
}
state_lock = threading.Lock()

hr_buffer = np.zeros(HR_BUFFER_SIZE)
hr_buffer_index = 0
hr_samples_seen = 0
hr_lock = threading.Lock()
heart_rate_history = deque(maxlen=HR_MOVING_AVG_WINDOW)


def adc_to_voltage(adc_value: int) -> float:
    """Convert a raw 12-bit ADC code from the ESP32-S3 into volts."""
    return (adc_value / ADC_MAX_VALUE) * VREF


# ---------------------------------------------------------------------------
# Incoming samples
# ---------------------------------------------------------------------------
class LiveFilter:
    """Real-time ECG cleaning (keeps its state between chunks):
       median despike -> 0.5 Hz high-pass -> mains notch -> 40 Hz low-pass.
       Input: volts (n, n_ch). Output: millivolts at the body (n, n_ch), baseline at 0."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.zi = None
        self.hist = None
        self.dc = None
        self.sos = None

    def process(self, x):
        n_ch = x.shape[1]
        key = (n_ch, bool(settings["live_filter"]), float(settings["mains_hz"]), float(settings["lp_hz"]))
        if key != self.key:
            self.key = key
            self.zi = self.hist = self.dc = None
            nyq = SAMPLE_RATE_HZ / 2.0
            nb, na = iirnotch(float(settings["mains_hz"]), 30.0, fs=SAMPLE_RATE_HZ)
            self.sos = np.vstack([
                butter(2, LIVE_HP_HZ / nyq, btype="highpass", output="sos"),
                tf2sos(nb, na),
                butter(4, float(settings["lp_hz"]) / nyq, btype="lowpass", output="sos"),
            ])
        if self.hist is None:
            self.hist = np.repeat(x[:1], LIVE_DESPIKE - 1, axis=0)
        ext = np.vstack([self.hist, x])
        self.hist = ext[-(LIVE_DESPIKE - 1):]
        y = np.median(sliding_window_view(ext, LIVE_DESPIKE, axis=0), axis=-1)

        if settings["live_filter"]:
            if self.zi is None:   # start from steady state -> no start-up spike
                self.zi = sosfilt_zi(self.sos)[:, :, None] * y[0][None, None, :]   # (sections, 2, channels)
            y, self.zi = sosfilt(self.sos, y, axis=0, zi=self.zi)
        else:                      # raw view: only remove the DC level
            if self.dc is None:
                self.dc = y[0].copy()
            out = np.empty_like(y)
            for i in range(len(y)):
                self.dc = self.dc * 0.998 + y[i] * 0.002
                out[i] = y[i] - self.dc
            y = out
        return y * 1000.0 / AMP_GAIN


live_lock = threading.Lock()
live_filter = LiveFilter()
live_gate = QrsGate(SAMPLE_RATE_HZ)   # flattens P / T waves on the live screen (QRS stays unchanged)
pending = []               # frames (volts) waiting for the next chunk


def _flush_locked():
    """Filter the pending frames, feed the heart-rate buffer and push one chunk to the browser."""
    global hr_buffer_index, hr_samples_seen
    x = np.asarray(pending, dtype=float)
    pending.clear()
    y = live_filter.process(x)
    n = len(y)
    with hr_lock:
        idxs = (hr_buffer_index + np.arange(n)) % HR_BUFFER_SIZE
        hr_buffer[idxs] = y[:, 0]
        hr_buffer_index = (hr_buffer_index + n) % HR_BUFFER_SIZE
        hr_samples_seen += n
    shown = live_gate.process(y, enabled=bool(settings["qrs_only"]))   # P & T waves -> flat line, QRS unchanged
    socketio.emit("ecg_chunk", {
        "fs": SAMPLE_RATE_HZ,
        "ch": np.round(shown.T, 3).tolist(),                 # filtered, mV, one list per channel
        "raw": [round(float(v), 3) for v in x[-1]],      # last raw sensor voltage per channel
        "rawv": np.round(x.T, 4).tolist(),               # raw sensor volts of EVERY channel for this chunk
    })


def _reset_live():
    """Forget filter state, pending samples and heart-rate history (new stream / reconnect)."""
    global hr_buffer_index, hr_samples_seen
    with live_lock:
        pending.clear()
        live_filter.reset()
        live_gate.reset()
    with hr_lock:
        hr_buffer[:] = 0
        hr_buffer_index = 0
        hr_samples_seen = 0
    heart_rate_history.clear()


def _ingest(volts, emit_live=True, idx=None, repaired=False):
    """Store one sample frame (list of volts, one per channel).
    Raw recording columns: time_seconds, ch1..chN_volts (as in v5.1/v6), then ch1..chN_adc (12-bit codes),
    device_sample_index and repaired (1 = this sample was rebuilt by interpolation after a lost frame)."""
    with state_lock:
        if state["recording"] and state["raw_writer"] is not None:
            if state["sample_count"] == 0:
                state["n_ch"] = len(volts)
                state["raw_writer"].writerow(
                    ["time_seconds"] + [f"ch{c + 1}_volts" for c in range(len(volts))]
                    + [f"ch{c + 1}_adc" for c in range(len(volts))] + ["device_sample_index", "repaired"])
            if len(volts) == state["n_ch"]:
                t = state["sample_count"] / SAMPLE_RATE_HZ
                state["raw"].extend(volts)
                state["raw_writer"].writerow(
                    [f"{t:.4f}"] + [f"{v:.5f}" for v in volts]
                    + [int(round(v / VREF * ADC_MAX_VALUE)) for v in volts]
                    + ["" if idx is None else idx, 1 if repaired else 0])
                state["sample_count"] += 1
                if state["sample_count"] % SAMPLE_RATE_HZ == 0 and state["raw_file"] is not None:
                    state["raw_file"].flush()       # at most 1 s of data is lost if the program is killed

    with live_lock:
        if pending and len(pending[0]) != len(volts):
            pending.clear()
        pending.append(volts)
        if len(pending) >= CHUNK_FRAMES:
            _flush_locked()


def on_frame(idx, adc_values):
    """Callback from WiFiReader for every frame; repairs dropped frames using the
    device's running sample index so the time axis stays exact."""
    volts = [adc_to_voltage(a) for a in adc_values]

    with state_lock:
        last_idx, last_volts = state["last_idx"], state["last_volts"]
        state["last_idx"], state["last_volts"] = idx, volts

    fill = []
    if last_idx is not None and idx > last_idx + 1 and len(last_volts) == len(volts):
        gap = idx - last_idx - 1
        if gap <= MAX_FILL_SAMPLES:
            for k in range(1, gap + 1):
                f = k / (gap + 1)
                fill.append([a + (b - a) * f for a, b in zip(last_volts, volts)])
            with state_lock:
                state["repaired"] += gap
        else:
            with state_lock:
                state["discontinuities"] += 1

    for k, v in enumerate(fill):
        _ingest(v, emit_live=False, idx=last_idx + 1 + k, repaired=True)
    _ingest(volts, emit_live=True, idx=idx)


# ---------------------------------------------------------------------------
# Heart rate (live display)
# ---------------------------------------------------------------------------
def apply_filter(buffer: np.ndarray) -> np.ndarray:
    return filtfilt(_FILTER_B, _FILTER_A, buffer)


def detect_r_peaks(filtered_signal: np.ndarray) -> np.ndarray:
    if filtered_signal.size == 0:
        return np.array([], dtype=int)
    if abs(filtered_signal.min()) > abs(filtered_signal.max()):
        filtered_signal = -filtered_signal      # leads can be inverted: detect the dominant polarity
    threshold = np.mean(filtered_signal) + 0.5 * np.std(filtered_signal)
    min_distance = int(0.3 * SAMPLE_RATE_HZ)  # 300ms refractory period
    peaks, _ = find_peaks(filtered_signal, height=threshold, distance=min_distance)
    return peaks


def calculate_heart_rate(r_peaks: np.ndarray):
    if len(r_peaks) < HR_PEAK_COUNT:
        return None
    recent_peaks = r_peaks[-HR_PEAK_COUNT:]
    rr_intervals = np.diff(recent_peaks) / SAMPLE_RATE_HZ
    if len(rr_intervals) == 0:
        return None
    avg_rr = np.mean(rr_intervals)
    if avg_rr <= 0:
        return None
    heart_rate_history.append(60.0 / avg_rr)
    return float(np.mean(heart_rate_history))


def heart_rate_worker():
    while True:
        time.sleep(HR_UPDATE_INTERVAL)
        with hr_lock:
            samples_seen = hr_samples_seen
            # unroll the circular buffer into chronological order
            buffer_copy = np.roll(hr_buffer, -hr_buffer_index)

        if samples_seen < HR_MIN_SAMPLES:
            socketio.emit("heart_rate", {"bpm": None, "status": "calculating"})
            continue
        try:
            filtered = apply_filter(buffer_copy)
            bpm = calculate_heart_rate(detect_r_peaks(filtered))
        except Exception as e:
            print(f"[HeartRate] calculation error: {e}")
            continue
        if bpm is None:
            socketio.emit("heart_rate", {"bpm": None, "status": "calculating"})
        else:
            socketio.emit("heart_rate", {"bpm": round(bpm, 1), "status": "ok"})


# ---------------------------------------------------------------------------
# Dataset (PTB-XL format) generation
# ---------------------------------------------------------------------------
def ptbxl_header():
    cols = ["ecg_id", "label"]
    for i in range(SEGMENT_SAMPLES):
        cols += [f"{lead}_{i}" for lead in LEAD_NAMES]
    return cols


def read_next_id() -> int:
    try:
        with open(ID_COUNTER_FILE) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 1


def write_next_id(value: int):
    with open(ID_COUNTER_FILE, "w") as f:
        f.write(str(value))


def process_recording(raw: np.ndarray):
    """raw: (samples, n_ch) volts at SAMPLE_RATE_HZ.
    Returns (segments[n_rows, SEGMENT_SAMPLES, 3] in mV @ TARGET_FS, discarded_seconds, warnings)."""
    warnings = []
    n_ch = raw.shape[1]
    skip = int(SKIP_SECONDS * SAMPLE_RATE_HZ)
    x = raw[skip:]
    if x.shape[0] < SAMPLE_RATE_HZ:
        return np.zeros((0, SEGMENT_SAMPLES, len(LEAD_NAMES))), 0.0, warnings

    nyq = SAMPLE_RATE_HZ / 2.0
    bp = butter(2, [BANDPASS_HZ[0] / nyq, BANDPASS_HZ[1] / nyq], btype="bandpass", output="sos")
    nb, na = iirnotch(float(settings["mains_hz"]), 30.0, fs=SAMPLE_RATE_HZ)
    notch = tf2sos(nb, na)
    down = SAMPLE_RATE_HZ // TARGET_FS

    filtered = []
    for c in range(min(n_ch, len(LEAD_NAMES))):
        v = x[:, c].astype(float)
        clipped = float(np.mean((v < 0.01) | (v > VREF - 0.01)))
        if clipped > 0.01:
            warnings.append(f"CH{c + 1} ({LEAD_NAMES[c]}): signal hit the 0 V / 3.3 V limits "
                            f"for {clipped * 100:.0f}% of the time - check electrodes/contact.")
        mv = (v - np.median(v)) * 1000.0 / AMP_GAIN           # remove DC, volts -> mV at the body
        y = sosfiltfilt(bp, mv)                               # 0.5-40 Hz, zero phase
        y = sosfiltfilt(notch, y)                             # mains hum
        filtered.append(y)

    # P / T waves -> flat line: R peaks are found on lead II (channel 1) at 500 Hz, then the window
    # around every R peak is kept unchanged and everything else is set to exactly 0.0
    mask100 = None
    if QRS_ONLY_DATASET:
        peaks = qrs_gate.detect_r_peaks(filtered[0], SAMPLE_RATE_HZ)
        mask100 = qrs_gate.make_mask(len(filtered[0]), peaks, SAMPLE_RATE_HZ)[::down]
        if len(peaks) == 0:
            warnings.append("No QRS complexes found - the dataset contains only zeros. "
                            "Check electrodes / AMP_GAIN (QRS_MIN_MV in qrs_gate.py).")

    channels = []
    for y in filtered:
        y = resample_poly(y, 1, down)                         # 500 Hz -> 100 Hz (anti-aliased)
        if mask100 is not None:
            y = y * mask100[:len(y)]                          # keep QRS, flatten P and T waves
        channels.append(y)
    n = min(len(c) for c in channels)
    rows = n // SEGMENT_SAMPLES
    out = np.zeros((rows, SEGMENT_SAMPLES, len(LEAD_NAMES)))  # leads without a sensor stay 0.0
    for c, y in enumerate(channels):
        out[:, :, c] = y[: rows * SEGMENT_SAMPLES].reshape(rows, SEGMENT_SAMPLES)
    discarded = (n - rows * SEGMENT_SAMPLES) / TARGET_FS
    if n_ch < len(LEAD_NAMES):
        missing = ", ".join(LEAD_NAMES[n_ch:])
        warnings.append(f"Only {n_ch} channel(s) connected: lead(s) {missing} are filled with 0.0.")
    return out, discarded, warnings


def save_ptbxl_csv(segments: np.ndarray, label: str, start_id: int, path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ptbxl_header())
        for i, seg in enumerate(segments):
            vals = [f"{v + 0.0:.3f}" for v in seg.reshape(-1)]   # t-major: II_0,V1_0,V5_0,II_1,...
            w.writerow([start_id + i, label] + vals)


# ---------------------------------------------------------------------------
# Device events
# ---------------------------------------------------------------------------
def _close_raw_locked():
    if state["raw_file"] is not None:
        state["raw_file"].close()
    state["raw_file"] = None
    state["raw_writer"] = None


def on_connect(addr):
    with state_lock:
        state["esp_ip"] = addr
    socketio.emit("device_status", {"connected": True, "esp_ip": addr})
    print(f"[WiFiReader] ESP32-S3 connected from {addr}")


def on_disconnect(addr):
    with state_lock:
        state["esp_ip"] = None
        state["recording"] = False
        _close_raw_locked()
        state["last_idx"] = None
        state["last_volts"] = None

    _reset_live()

    socketio.emit("device_status", {"connected": False, "esp_ip": None})
    socketio.emit("heart_rate", {"bpm": None, "status": "calculating"})
    print(f"[WiFiReader] ESP32-S3 disconnected ({addr})")


reader = WiFiReader(on_frame=on_frame, on_connect=on_connect, on_disconnect=on_disconnect,
                    host=ESP32_HOST, port=WIFI_PORT)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/config", methods=["GET"])
def api_config():
    return jsonify({
        "labels": LABELS, "leads": LEAD_NAMES, "target_fs": TARGET_FS,
        "segment_seconds": SEGMENT_SECONDS, "skip_seconds": SKIP_SECONDS,
        "next_ecg_id": read_next_id(),
        "live_filter": settings["live_filter"], "mains_hz": settings["mains_hz"],
        "lp_hz": settings["lp_hz"], "qrs_only": settings["qrs_only"],
        "amp_gain": AMP_GAIN,
    })


@app.route("/api/live_filter", methods=["POST"])
def api_live_filter():
    """Live display filter on/off and mains frequency (50/60 Hz)."""
    body = request.get_json(silent=True) or {}
    if "on" in body:
        settings["live_filter"] = bool(body["on"])
    if "qrs_only" in body:
        settings["qrs_only"] = bool(body["qrs_only"])
    if "mains_hz" in body:
        try:
            mains = float(body["mains_hz"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "mains_hz must be 50 or 60"}), 400
        if mains not in (50.0, 60.0):
            return jsonify({"ok": False, "error": "mains_hz must be 50 or 60"}), 400
        settings["mains_hz"] = mains
    if "lp_hz" in body:
        try:
            lp = float(body["lp_hz"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "lp_hz must be 20, 30 or 40"}), 400
        if lp not in (20.0, 30.0, 40.0):
            return jsonify({"ok": False, "error": "lp_hz must be 20, 30 or 40"}), 400
        settings["lp_hz"] = lp
    return jsonify({"ok": True, **settings})


@app.route("/api/status", methods=["GET"])
def api_status():
    with state_lock:
        n_ch = state["n_ch"]
        secs = state["sample_count"] / SAMPLE_RATE_HZ
        usable = max(0.0, secs - SKIP_SECONDS)
        return jsonify({
            "connected": reader.connected,
            "esp_ip": state["esp_ip"],
            "server_ip": get_local_ip(),
            "scan_networks": scan_networks(),
            "mdns_name": MDNS_NAME,
            "manual_host": reader.manual_host,
            "server_port": WIFI_PORT,
            "recording": state["recording"],
            "sample_count": state["sample_count"],
            "recorded_seconds": round(secs, 1),
            "n_ch": n_ch,
            "segments_ready": int(usable // SEGMENT_SECONDS),
            "repaired": state["repaired"],
        })


@app.route("/api/esp_host", methods=["POST"])
def api_esp_host():
    """Set the ESP32-S3 IP typed in the web page ("" = automatic search)."""
    body = request.get_json(silent=True) or {}
    host = str(body.get("host", "")).strip()
    if len(host) > 100 or any(c in host for c in " /\\\"'<>"):
        return jsonify({"ok": False, "error": "Invalid host"}), 400
    reader.set_host(host)
    return jsonify({"ok": True, "host": host})


@app.route("/api/start", methods=["POST"])
def api_start():
    body = request.get_json(silent=True) or {}
    label = body.get("label", LABELS[0])
    if label not in LABELS:
        return jsonify({"ok": False, "error": f"Unknown label '{label}'"}), 400
    try:
        start_id = int(body["start_id"]) if body.get("start_id") not in (None, "") else read_next_id()
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "start_id must be a number"}), 400

    with state_lock:
        if not reader.connected:
            return jsonify({"ok": False, "error": "ESP32-S3 is not connected"}), 400
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_path = None
        if SAVE_RAW:
            raw_path = os.path.join(DATA_DIR, f"raw_{ts}.csv")
            state["raw_file"] = open(raw_path, "w", newline="")
            state["raw_writer"] = csv.writer(state["raw_file"])
        else:
            state["raw_file"] = None
            state["raw_writer"] = csv.writer(open(os.devnull, "w"))
        state["raw_path"] = raw_path
        state["raw"] = array.array("f")
        state["n_ch"] = 0
        state["sample_count"] = 0
        state["label"] = label
        state["start_id"] = start_id
        state["last_idx"] = None
        state["last_volts"] = None
        state["repaired"] = 0
        state["discontinuities"] = 0
        state["recording"] = True

    _reset_live()
    reader.send_command("START")
    return jsonify({"ok": True, "label": label, "start_id": start_id})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    reader.send_command("STOP")
    time.sleep(0.15)  # let in-flight frames arrive

    with state_lock:
        was_recording = state["recording"]
        state["recording"] = False
        raw = np.frombuffer(state["raw"], dtype=np.float32).copy()
        n_ch = state["n_ch"]
        label, start_id = state["label"], state["start_id"]
        raw_path = state["raw_path"]
        repaired, discont = state["repaired"], state["discontinuities"]
        _close_raw_locked()

    if not was_recording or n_ch == 0 or raw.size == 0:
        return jsonify({"ok": False, "error": "No samples were recorded."})

    raw = raw.reshape(-1, n_ch)
    duration = raw.shape[0] / SAMPLE_RATE_HZ
    segments, discarded, warnings = process_recording(raw)
    if repaired:
        warnings.append(f"{repaired} dropped sample(s) were rebuilt by interpolation.")
    if discont:
        warnings.append(f"{discont} large gap(s) in the stream could not be repaired.")

    # Run the trained model separately from dataset export. This path never uses
    # QRS-masked data, because the classifier was not trained on flattened P/T waves.
    predictions, prediction_warnings = predict_ecg_segments(raw)
    warnings.extend(prediction_warnings)

    result = {"ok": True, "duration_s": round(duration, 1), "samples": int(raw.shape[0]),
              "raw_file": os.path.basename(raw_path) if raw_path else None,
              "rows": int(segments.shape[0]), "label": label, "warnings": warnings,
              "discarded_s": round(discarded, 1), "csv_file": None,
              "model_predictions": predictions,
              "model_note": "Experimental screening output only; not a medical diagnosis."}

    if segments.shape[0] == 0:
        need = SKIP_SECONDS + SEGMENT_SECONDS
        result["message"] = (f"Recording too short ({duration:.1f} s). Record at least {need:.0f} s "
                             f"for one {SEGMENT_SECONDS}-second row.")
        return jsonify(result)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_name = f"ecg_ptbxl_{ts}.csv"
    save_ptbxl_csv(segments, label, start_id, os.path.join(DATA_DIR, csv_name))
    write_next_id(start_id + segments.shape[0])
    result.update({"csv_file": csv_name, "first_id": start_id,
                   "last_id": start_id + segments.shape[0] - 1})
    return jsonify(result)


@app.route("/api/downloads", methods=["GET"])
def api_downloads():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    return jsonify({"files": files})


@app.route("/download/<path:filename>", methods=["GET"])
def download_csv(filename):
    return send_from_directory(DATA_DIR, filename, as_attachment=True)


# ---------------------------------------------------------------------------
# Live model prediction worker
# ---------------------------------------------------------------------------
LIVE_PREDICTION_INTERVAL_S = 2.0
LIVE_WINDOW_SECONDS = SKIP_SECONDS + SEGMENT_SECONDS  # 2 s settling + 10 s model window

# ---------------------------------------------------------------------------
# Telegram alert policy for LIVE model predictions
# ---------------------------------------------------------------------------
# These are configurable demo rules, NOT clinically validated thresholds.
# Every arrhythmia / conduction class the model can output is included by default.
# Left out on purpose: normal_sinus, other/unlabeled, paced_rhythm, sinus_arrhythmia
# (normal variant). Override with TELEGRAM_ALERT_CLASSES in .env (comma separated).
DEFAULT_TELEGRAM_ALERT_CLASSES = {
    "atrial_fibrillation",
    "atrial_flutter",
    "complete_lbbb",
    "complete_rbbb",
    "first_degree_avb",
    "second_degree_avb",
    "incomplete_lbbb",
    "incomplete_rbbb",
    "intraventricular_conduction_delay",
    "paroxysmal_svt",
    "premature_atrial_contraction",
    "premature_ventricular_contraction",
    "sinus_bradycardia",
    "sinus_tachycardia",
    "supraventricular_arrhythmia",
    "wpw",
}
TELEGRAM_ALERT_CLASSES = {
    item.strip() for item in os.getenv(
        "TELEGRAM_ALERT_CLASSES", ",".join(sorted(DEFAULT_TELEGRAM_ALERT_CLASSES))
    ).split(",") if item.strip()
}
try:
    TELEGRAM_MIN_SCORE_PERCENT = float(os.getenv("TELEGRAM_MIN_SCORE_PERCENT", "80"))
    TELEGRAM_CONFIRM_WINDOWS = max(1, int(os.getenv("TELEGRAM_CONFIRM_WINDOWS", "2")))
    TELEGRAM_COOLDOWN_SECONDS = max(0, int(os.getenv("TELEGRAM_COOLDOWN_SECONDS", "300")))
    TELEGRAM_RETRY_SECONDS = max(0, int(os.getenv("TELEGRAM_RETRY_SECONDS", "60")))
except ValueError:
    TELEGRAM_MIN_SCORE_PERCENT = 80.0
    TELEGRAM_CONFIRM_WINDOWS = 2
    TELEGRAM_COOLDOWN_SECONDS = 300
    TELEGRAM_RETRY_SECONDS = 60


def live_prediction_worker():
    """Run experimental predictions and send rate-limited Telegram alerts.

    Requires exactly three channels in II, V1, V5 order and a clean signal
    (no clipping / flat lead). A Telegram alert is sent only after the same
    configured class is predicted for the required number of consecutive
    windows and its model score meets the demo threshold. If a send fails,
    the next attempt waits TELEGRAM_RETRY_SECONDS. Scores are not calibrated
    clinical confidence and these rules are not medical-grade detection criteria.
    """
    last_prediction_sample = 0
    last_channel_warning = None
    last_quality_warning = None
    candidate_class = None
    candidate_count = 0
    last_alert_class = None
    last_alert_time = 0.0
    next_send_allowed = 0.0
    required_samples = int(LIVE_WINDOW_SECONDS * SAMPLE_RATE_HZ)
    step_samples = int(LIVE_PREDICTION_INTERVAL_S * SAMPLE_RATE_HZ)

    while True:
        time.sleep(0.5)
        try:
            with state_lock:
                recording = bool(state["recording"])
                n_ch = int(state["n_ch"] or 0)
                sample_count = int(state["sample_count"] or 0)
                # Copy only the tail needed for one window (not the whole recording).
                need = required_samples * n_ch
                if recording and need and sample_count >= required_samples:
                    raw_flat = np.frombuffer(state["raw"], dtype=np.float32)[-need:].copy()
                else:
                    raw_flat = np.empty(0, dtype=np.float32)

            if not recording:
                last_prediction_sample = 0
                last_channel_warning = None
                last_quality_warning = None
                candidate_class = None
                candidate_count = 0
                last_alert_class = None
                last_alert_time = 0.0
                next_send_allowed = 0.0
                continue

            if n_ch != 3:
                candidate_class = None
                candidate_count = 0
                warning_key = (n_ch, sample_count // SAMPLE_RATE_HZ)
                if warning_key != last_channel_warning and sample_count >= SAMPLE_RATE_HZ * 2:
                    socketio.emit("ecg_prediction", {
                        "status": "unavailable",
                        "message": (
                            f"Live prediction needs 3 channels (II, V1, V5); "
                            f"the device is currently providing {n_ch}."
                        ),
                        "note": "Experimental output only; not a medical diagnosis."
                    })
                    last_channel_warning = warning_key
                continue

            if sample_count < required_samples or raw_flat.size < required_samples * n_ch:
                continue
            if last_prediction_sample and sample_count - last_prediction_sample < step_samples:
                continue

            rolling = raw_flat.reshape(-1, n_ch)   # exactly the last 12 s, volts
            last_prediction_sample = sample_count

            # Signal-quality gate: never feed noise / lead-off windows to the model.
            quality_ok, quality_reason = signal_quality_ok(rolling)
            if not quality_ok:
                candidate_class = None
                candidate_count = 0
                if quality_reason != last_quality_warning:
                    print(f"[ECG Model] Prediction skipped: {quality_reason}")
                    last_quality_warning = quality_reason
                socketio.emit("ecg_prediction", {
                    "status": "unavailable",
                    "message": f"Poor signal quality: {quality_reason}",
                    "note": "Experimental output only; not a medical diagnosis."
                })
                continue
            last_quality_warning = None

            predictions, warnings = predict_ecg_segments(rolling)
            if predictions:
                latest = predictions[-1]
                predicted_class = latest["predicted_class"]
                score_percent = float(latest["score_percent"])

                socketio.emit("ecg_prediction", {
                    "status": "ok",
                    "predicted_class": predicted_class,
                    "score_percent": score_percent,
                    "window_seconds": SEGMENT_SECONDS,
                    "recording_seconds": round(sample_count / SAMPLE_RATE_HZ, 1),
                    "note": "Experimental output only; not a medical diagnosis."
                })

                is_alert_candidate = (
                    predicted_class in TELEGRAM_ALERT_CLASSES
                    and score_percent >= TELEGRAM_MIN_SCORE_PERCENT
                )
                if is_alert_candidate:
                    if predicted_class == candidate_class:
                        candidate_count += 1
                    else:
                        candidate_class = predicted_class
                        candidate_count = 1

                    now = time.time()
                    cooldown_complete = now - last_alert_time >= TELEGRAM_COOLDOWN_SECONDS
                    class_changed = predicted_class != last_alert_class

                    if (candidate_count >= TELEGRAM_CONFIRM_WINDOWS
                            and (last_alert_class is None or class_changed or cooldown_complete)
                            and now >= next_send_allowed):
                        message = (
                            "ECG MONITORING SYSTEM - MODEL ALERT\n\n"
                            f"Predicted class: {predicted_class}\n"
                            f"Model score: {score_percent:.1f}%\n"
                            f"Recording time: {sample_count / SAMPLE_RATE_HZ:.1f} s\n\n"
                            "Experimental screening output only. This is not a "
                            "medical diagnosis. Please verify the ECG signal."
                        )
                        if send_telegram_alert(message):
                            last_alert_class = predicted_class
                            last_alert_time = time.time()
                            next_send_allowed = 0.0
                        else:
                            # Telegram unreachable / rejected: back off instead of retrying every 5 s.
                            next_send_allowed = time.time() + TELEGRAM_RETRY_SECONDS
                else:
                    candidate_class = None
                    candidate_count = 0
                    # A non-alert window breaks the alert episode; a later
                    # recurrence can notify again after confirmation.
                    last_alert_class = None
            else:
                candidate_class = None
                candidate_count = 0
                socketio.emit("ecg_prediction", {
                    "status": "unavailable",
                    "message": warnings[0] if warnings else "No prediction available yet.",
                    "note": "Experimental output only; not a medical diagnosis."
                })
        except Exception as exc:
            print(f"[ECG Model] Live prediction error: {exc}")
            socketio.emit("ecg_prediction", {
                "status": "error",
                "message": "Live prediction failed. Check the backend console.",
                "note": "Experimental output only; not a medical diagnosis."
            })


if __name__ == "__main__":
    # Set TELEGRAM_TEST_ON_START=true in .env for a one-time connection test.
    # Remove/disable it after confirming the message arrives.
    if TELEGRAM_TEST_ON_START:
        send_telegram_alert("ECG Monitoring System: Telegram connection test successful.")

    # Make sure the alert names really exist in the model; otherwise alerts never fire.
    unknown_alert_classes = TELEGRAM_ALERT_CLASSES - set(CLASS_NAMES)
    if unknown_alert_classes:
        print("[Telegram] WARNING: these alert classes are NOT outputs of the model and "
              f"will never trigger: {sorted(unknown_alert_classes)}")
        print(f"[Telegram] Model class names are: {CLASS_NAMES}")
        print("[Telegram] Fix TELEGRAM_ALERT_CLASSES in .env (or the default set in app.py).")
    if not (TELEGRAM_ALERT_CLASSES & set(CLASS_NAMES)):
        print("[Telegram] ERROR: no alert class matches the model's classes - NO alert can be sent.")

    print(f"[Telegram] Live alert classes: {sorted(TELEGRAM_ALERT_CLASSES)}")
    print(f"[Telegram] Demo score threshold: {TELEGRAM_MIN_SCORE_PERCENT:.1f}% | "
          f"consecutive windows: {TELEGRAM_CONFIRM_WINDOWS} | "
          f"cooldown: {TELEGRAM_COOLDOWN_SECONDS}s | retry after failure: {TELEGRAM_RETRY_SECONDS}s")
    reader.start()
    threading.Thread(target=heart_rate_worker, daemon=True).start()
    threading.Thread(target=live_prediction_worker, daemon=True).start()
    print("=" * 70)
    print("ECG backend started. Open the web UI:  http://localhost:5000")
    print(f"It now looks for the ESP32-S3 (TCP port {WIFI_PORT}) on: {', '.join(scan_networks())}")
    print(f"and via the name {MDNS_NAME}. The PC must be on the SAME Wi-Fi as the ESP32-S3.")
    print("No IP has to be set in the sketch. If the search fails, type the ESP32's IP")
    print("(shown in the Arduino Serial Monitor) into the box on the web page.")
    print("=" * 70)
    try:
        socketio.run(app, host="0.0.0.0", port=5000, debug=False, use_reloader=False,
                     allow_unsafe_werkzeug=True)
    except TypeError:   # older Flask-SocketIO without that option
        socketio.run(app, host="0.0.0.0", port=5000, debug=False, use_reloader=False)