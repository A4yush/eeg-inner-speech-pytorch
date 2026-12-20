"""Load the OpenNeuro ds003626 'Inner Speech' derivatives into NumPy arrays.

Each trial: 128 EEG channels, 256 Hz, epoch -0.5 to 4.0 s around the visual cue.
Labels (events.dat column 1): 0 = up ("arriba"), 1 = down, 2 = right, 3 = left.
Condition (column 2): 0 = pronounced speech, 1 = inner speech, 2 = visualised.
Following Nieto et al. (2022) we keep the action interval, 1.0 to 3.5 s.
"""
from pathlib import Path
import numpy as np

CLASSES = ["up", "down", "right", "left"]
CONDITIONS = {"pronounced": 0, "inner": 1, "visualized": 2}


def _session_files(root, subject, session):
    d = Path(root) / "derivatives" / f"sub-{subject:02d}" / f"ses-{session:02d}"
    stem = f"sub-{subject:02d}_ses-{session:02d}"
    return d / f"{stem}_eeg-epo.fif", d / f"{stem}_events.dat"


def build_cache(root, cache, tmin=1.0, tmax=3.5, sfreq=128.0):
    """Read all subjects/sessions once, crop, resample and save a compact .npz."""
    import mne
    X, y, cond, subj, sess = [], [], [], [], []
    for s in range(1, 11):
        for ses in (1, 2, 3):
            fif, evf = _session_files(root, s, ses)
            if not fif.exists():
                continue
            ep = mne.read_epochs(fif, preload=True, verbose=False)
            ev = np.load(evf, allow_pickle=True)
            ep.crop(tmin, tmax, include_tmax=False)
            ep.resample(sfreq, verbose=False)
            X.append(ep.get_data().astype(np.float32))
            y.append(ev[:, 1]); cond.append(ev[:, 2])
            subj.append(np.full(len(ev), s)); sess.append(np.full(len(ev), ses))
            print(f"sub-{s:02d} ses-{ses:02d}: {len(ev)} trials", flush=True)
    np.savez(cache, X=np.concatenate(X), y=np.concatenate(y).astype(np.int64),
             cond=np.concatenate(cond), subj=np.concatenate(subj), sess=np.concatenate(sess))
    Path(cache).parent.mkdir(parents=True, exist_ok=True)


def load(cache, condition="inner", decim=2):
    """Return z-scored trials for one condition. decim=2 takes 128 Hz down to 64 Hz
    (anti-aliased with scipy.signal.decimate) to keep CPU training fast."""
    d = np.load(cache)
    m = d["cond"] == CONDITIONS[condition]
    X = d["X"][m]
    if decim > 1:
        from scipy.signal import decimate
        X = decimate(X, decim, axis=-1, zero_phase=True)
    # per-trial, per-channel z-scoring (no information shared across trials)
    X = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-6)
    return X.astype(np.float32), d["y"][m], d["subj"][m], d["sess"][m]
