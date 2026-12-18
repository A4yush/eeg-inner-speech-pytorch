"""Crop to the 1.0-3.5 s action interval, resample to 128 Hz and save one .npz (about 0.9 GB)."""
import sys
from eegspeech.data import build_cache
root = sys.argv[1] if len(sys.argv) > 1 else "data/ds003626"
build_cache(root, "cache/inner_speech_128hz.npz")
