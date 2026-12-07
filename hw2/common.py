"""Общие настройки, сохранение метаданных и воспроизводимость."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int, threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def choose_device(requested: str) -> torch.device:
    if requested == 'auto':
        requested = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS недоступен. Проверьте native arm64 Python на Mac или выберите --device cpu.')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна.')
    return torch.device(requested)


def environment() -> dict:
    packages = {}
    for package in ['torch', 'torchvision', 'numpy', 'onnx', 'onnxruntime', 'esp-ppq', 'Pillow', 'psutil']:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        'platform': platform.platform(), 'machine': platform.machine(),
        'processor': platform.processor(), 'python': sys.version,
        'logical_cpus': os.cpu_count(), 'packages': packages,
        'mps_available': torch.backends.mps.is_available(),
        'cuda_available': torch.cuda.is_available(),
        'measurement_note': 'CPU этого компьютера. Эти значения не являются скоростью ESP32-S3.',
    }
