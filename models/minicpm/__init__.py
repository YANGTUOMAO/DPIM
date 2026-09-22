"""MiniCPM-o 4.5 LASM and S2H experiments."""
import os
from pathlib import Path

_cache = Path(__file__).resolve().parent / '.cache'
os.environ.setdefault('HF_MODULES_CACHE', str(_cache / 'hf_modules'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(_cache / 'numba'))
