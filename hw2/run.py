"""Единая точка входа для воспроизводимого обучения и сравнения моделей."""
import argparse
import json
from pathlib import Path

import torch

from .experiment import run_experiment
from .train import train_experiment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['all', 'train', 'evaluate'], default='all')
    p.add_argument('--config', default='configs/hw2_full.json')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--results', default='results/hw2_m1')
    p.add_argument('--artifacts', default='artifacts/hw2_m1')
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--baseline-checkpoint')
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    torch.hub.set_dir(str(Path(args.data_dir).resolve() / 'torch-cache'))
    if args.stage in ('all', 'train'):
        train_experiment(config, args.data_dir, args.results, args.artifacts,
                         args.device, args.baseline_checkpoint, args.resume)
    if args.stage in ('all', 'evaluate'):
        run_experiment(config, args.data_dir, args.results, args.artifacts)


if __name__ == '__main__':
    main()
