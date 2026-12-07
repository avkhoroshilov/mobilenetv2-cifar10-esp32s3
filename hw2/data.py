"""CIFAR-10: фиксированное стратифицированное разбиение 45000 / 5000 / 10000."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from .common import write_json

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def image_transform(image_size=96, training=False):
    operations = []
    if training:
        operations += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    operations += [transforms.Resize((image_size, image_size), InterpolationMode.BILINEAR, antialias=True),
                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(operations)


def make_split(labels, seed=42, calibration_size=1000):
    if calibration_size % 10 or not 320 <= calibration_size <= 45000:
        raise ValueError('Размер калибровки должен быть кратным 10, от 320 до 45000.')
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train, validation, calibration = [], [], []
    for c in range(10):
        indices = np.flatnonzero(labels == c)
        rng.shuffle(indices)
        val_c = indices[:500]
        train_c = indices[500:]
        validation.extend(val_c.tolist())
        train.extend(train_c.tolist())
        calibration.extend(train_c[:calibration_size // 10].tolist())
    for indices in [train, validation, calibration]:
        rng.shuffle(indices)
    split = {'seed': seed, 'train': train, 'validation': validation, 'calibration': calibration}
    split['sha256'] = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    return split


def _worker_seed(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed); random.seed(seed)


def loader(dataset, batch_size, workers=0, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=False, persistent_workers=workers > 0,
                      worker_init_fn=_worker_seed, generator=generator, drop_last=False)


def load_data(root, result_dir, seed=42, image_size=96, calibration_size=1000, download=True):
    train_aug = datasets.CIFAR10(root, train=True, download=download,
                                transform=image_transform(image_size, True))
    train_plain = datasets.CIFAR10(root, train=True, download=False,
                                  transform=image_transform(image_size, False))
    test = datasets.CIFAR10(root, train=False, download=download,
                           transform=image_transform(image_size, False))
    split = make_split(train_plain.targets, seed, calibration_size)
    destination = Path(result_dir) / 'split.json'
    if destination.exists() and json.loads(destination.read_text()) != split:
        raise ValueError('Существующее разбиение отличается. Выберите новый каталог результатов.')
    write_json(destination, split)
    return {
        'train': Subset(train_aug, split['train']),
        'validation': Subset(train_plain, split['validation']),
        'calibration': Subset(train_plain, split['calibration']),
        'test': test, 'raw_train': train_plain, 'split': split,
    }
