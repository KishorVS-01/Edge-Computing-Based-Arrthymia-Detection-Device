"""
QRS gate - keeps only the QRS complex of an ECG and flattens P and T waves
==========================================================================
Everything outside a short window around every detected R peak is set to 0 mV
(a perfectly straight baseline).  Inside the window the signal is passed through
UNCHANGED, so the QRS complex looks exactly like it did before.

Two ways to use it:
  * qrs_only(x, fs)          - whole recording at once (used for the dataset CSV)
  * QrsGate(fs).process(y)   - real time, chunk by chunk (used for the live screen).
                               The live picture is delayed by LIVE_DELAY_S so that the
                               R peak is known before the samples around it are drawn.

Tune the window with QRS_PRE_S / QRS_POST_S / QRS_TAPER_S.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

# --- window around every R peak (seconds) ---------------------------------
QRS_PRE_S = 0.050     # kept unchanged BEFORE the R peak  (Q wave + start of QRS)
QRS_POST_S = 0.070    # kept unchanged AFTER the R peak   (S wave + end of QRS)
QRS_TAPER_S = 0.020   # smooth cosine fade to the flat line on each side (avoids a hard step)
# --- detection ---------------------------------------------------------------
QRS_MIN_MV = 0.05     # ignore "beats" smaller than this (noise / loose electrode) -> flat line
MIN_RR_S = 0.25       # two R peaks can not be closer than this
# --- live mode -----------------------------------------------------------------
LIVE_BUFFER_S = 3.0   # signal history used to find the R peaks
LIVE_DELAY_S = 0.30   # the live picture is shown this much later (needed to see the whole QRS)


def detect_r_peaks(sig, fs):
    """Return sample positions of the R peaks of a 1-D filtered ECG (mV, baseline ~0).
    Works for upright, inverted and wide / premature beats."""
    sig = np.asarray(sig, dtype=float)
    if sig.size < int(0.5 * fs):
        return np.array([], dtype=int)
    nyq = fs / 2.0
    # QRS energy lives at roughly 5-25 Hz; P and T waves are slow and fall outside it
    sos = butter(2, [5.0 / nyq, min(25.0, 0.9 * nyq) / nyq], btype="bandpass", output="sos")
    d = np.abs(np.gradient(sosfiltfilt(sos, sig)))
    win = max(1, int(0.04 * fs))
    enh = np.convolve(d, np.ones(win) / win, mode="same")          # smoothed QRS "slope energy"
    top = float(enh.max())
    if top <= 0:
        return np.array([], dtype=int)
    cand, _ = find_peaks(enh, height=0.15 * top, distance=max(1, int(MIN_RR_S * fs)))
    if cand.size == 0:
        return np.array([], dtype=int)
    med = float(np.median(enh[cand]))
    cand = cand[enh[cand] >= 0.25 * med]                            # drop leftovers (large T waves, noise)

    peaks = []
    r = max(1, int(0.04 * fs))
    for c in cand:                                                  # snap to the real R peak (largest |signal|)
        a, b = max(0, c - r), min(sig.size, c + r + 1)
        p = a + int(np.argmax(np.abs(sig[a:b])))
        if abs(sig[p]) >= QRS_MIN_MV:
            peaks.append(p)
    return np.unique(np.asarray(peaks, dtype=int))


def make_mask(n, peaks, fs):
    """Weight 0..1 for each sample: 1 inside the QRS window, cosine fade, 0 elsewhere."""
    mask = np.zeros(n)
    pre, post, tap = int(round(QRS_PRE_S * fs)), int(round(QRS_POST_S * fs)), max(1, int(round(QRS_TAPER_S * fs)))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(1, tap + 1) / (tap + 1)))   # rises 0 -> 1
    shape = np.concatenate([ramp, np.ones(pre + post + 1), ramp[::-1]])
    for p in peaks:
        start = p - pre - tap
        a, b = max(0, start), min(n, start + shape.size)
        if b > a:
            mask[a:b] = np.maximum(mask[a:b], shape[a - start:b - start])
    return mask


def qrs_only(x, fs, detect_channel=0):
    """x: (samples, channels) or (samples,) filtered ECG in mV.
    R peaks are found on `detect_channel`; the same window is applied to every channel.
    Returns an array of the same shape with P / T waves (everything outside the QRS) = 0."""
    x = np.asarray(x, dtype=float)
    one_d = x.ndim == 1
    x2 = x[:, None] if one_d else x
    peaks = detect_r_peaks(x2[:, min(detect_channel, x2.shape[1] - 1)], fs)
    out = x2 * make_mask(x2.shape[0], peaks, fs)[:, None]
    return out[:, 0] if one_d else out


class QrsGate:
    """Real-time version. process(y) takes the next chunk (n, channels) and returns a chunk of the
    same size, delayed by LIVE_DELAY_S, with P and T waves flattened."""

    def __init__(self, fs):
        self.fs = fs
        self.reset()

    def reset(self):
        self.buf = None

    def process(self, y, enabled=True):
        y = np.asarray(y, dtype=float)
        n, ch = y.shape
        size = int(LIVE_BUFFER_S * self.fs)
        delay = int(LIVE_DELAY_S * self.fs)
        if self.buf is None or self.buf.shape[1] != ch:
            self.buf = np.zeros((size, ch))                          # starts flat -> picture starts flat
        self.buf = np.vstack([self.buf[n:], y]) if n < size else y[-size:].copy()
        if not enabled:
            return y                                                 # gate off: unchanged, no delay
        ref = int(np.argmax(self.buf.std(axis=0)))                   # R peaks are found on the strongest channel
        peaks = detect_r_peaks(self.buf[:, ref], self.fs)
        masked = self.buf * make_mask(size, peaks, self.fs)[:, None]
        return masked[size - delay - n: size - delay]
