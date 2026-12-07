"""Дообучение baseline и постепенный структурный pruning с восстановлением качества."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn

from .common import choose_device, environment, seed_everything, write_json
from .data import load_data, loader
from .model import load_checkpoint, make_model, model_profile, save_checkpoint
from .pruning import prune_model


@torch.inference_mode()
def accuracy(model, batches, device):
    model.eval()
    correct = total = 0
    for x, y in batches:
        pred = model(x.to(device, memory_format=torch.channels_last)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def fit_phase(model, train_batches, val_batches, device, epochs, lr, weight_decay,
              stage, checkpoint, metadata, history, freeze_features=False):
    # Warm-up обучает только новую голову. В этот момент BatchNorm backbone тоже заморожен.
    for p in model.features.parameters():
        p.requires_grad_(not freeze_features)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss()
    best_acc = accuracy(model, val_batches, device)
    save_checkpoint(checkpoint, model, {**metadata, 'validation_accuracy': best_acc, 'best_stage': stage, 'best_epoch': 0})
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_features:
            model.features.eval()
        loss_sum = seen = correct = 0
        started = time.perf_counter()
        for batch, (x, y) in enumerate(train_batches, 1):
            x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)
            correct += int((logits.detach().argmax(1) == y).sum().item())
            seen += len(y)
            if batch % 200 == 0:
                print(f'{stage} epoch={epoch}/{epochs} batch={batch}/{len(train_batches)} loss={loss_sum / seen:.4f}', flush=True)
        if device.type == 'mps':
            torch.mps.synchronize()
        train_s = time.perf_counter() - started
        val_started = time.perf_counter()
        val_acc = accuracy(model, val_batches, device)
        row = {'stage': stage, 'epoch': epoch, 'train_loss': loss_sum / seen,
               'train_accuracy': correct / seen, 'validation_accuracy': val_acc,
               'train_seconds': train_s, 'validation_seconds': time.perf_counter() - val_started,
               'learning_rate': optimizer.param_groups[0]['lr'], 'train_samples': seen}
        history.append(row)
        write_json(Path(checkpoint).parent / 'training_history_running.json', history)
        print(json.dumps(row), flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(checkpoint, model, {**metadata, 'validation_accuracy': val_acc,
                                                'best_stage': stage, 'best_epoch': epoch})
        scheduler.step()
    best, best_metadata = load_checkpoint(checkpoint)
    model.load_state_dict(best.state_dict())
    for p in model.parameters():
        p.requires_grad_(True)
    return best_metadata


def train_experiment(config, data_dir, result_dir, artifact_dir, device_name='auto',
                     baseline_checkpoint=None, skip_existing=False):
    result_dir, artifact_dir = Path(result_dir), Path(artifact_dir)
    result_dir.mkdir(parents=True, exist_ok=True); artifact_dir.mkdir(parents=True, exist_ok=True)
    config_path = result_dir / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Конфигурация существующего запуска отличается; выберите другой каталог.')
    write_json(config_path, config)
    seed_everything(config['seed'], config['torch_threads'])
    device = choose_device(device_name)
    env = environment(); env['training_device'] = str(device)
    write_json(result_dir / 'training_environment.json', env)
    data = load_data(data_dir, result_dir, config['seed'], config['image_size'], config['calibration_size'])
    train_batches = loader(data['train'], config['batch_size'], config['workers'], True, config['seed'])
    val_batches = loader(data['validation'], config['eval_batch_size'], config['workers'])
    history_path = result_dir / 'training_history.json'
    history = json.loads(history_path.read_text()) if skip_existing and history_path.exists() else []
    metadata = {'image_size': config['image_size'], 'classes': 10, 'split_sha256': data['split']['sha256'],
                'source_weights': 'MobileNet_V2_Weights.IMAGENET1K_V2', 'pruning_manifest': {}, 'prune_ratio': 0.0,
                'preprocessing': {'resize': 'PIL bilinear', 'mean': [0.485, .456, .406], 'std': [.229, .224, .225]},
                'seed': config['seed'], 'architecture': 'torchvision.mobilenet_v2',
                'training_config': config, 'training_memory_format': 'channels_last'}
    baseline_path = artifact_dir / 'baseline_fp32.pt'
    if baseline_checkpoint or (skip_existing and baseline_path.exists()):
        model, metadata = load_checkpoint(baseline_checkpoint or baseline_path)
        if metadata['split_sha256'] != data['split']['sha256'] or metadata['image_size'] != config['image_size']:
            raise ValueError('Checkpoint использует другое разбиение или размер входа.')
        if metadata.get('pruning_manifest'):
            raise ValueError('Для baseline нужен исходный, не pruned checkpoint.')
        save_checkpoint(baseline_path, model, metadata)
        model.to(device, memory_format=torch.channels_last)
    else:
        if baseline_path.exists():
            raise FileExistsError('Baseline уже существует. Выберите новый каталог или используйте --resume.')
        model = make_model(pretrained=True).to(device, memory_format=torch.channels_last)
        if config['warmup_epochs']:
            metadata = fit_phase(model, train_batches, val_batches, device, config['warmup_epochs'],
                                 config['warmup_lr'], config['weight_decay'], 'head_warmup',
                                 artifact_dir / 'head_warmup.pt', metadata, history, True)
        metadata = fit_phase(model, train_batches, val_batches, device, config['baseline_epochs'],
                             config['baseline_lr'], config['weight_decay'], 'baseline',
                             baseline_path, metadata, history)
    write_json(result_dir / 'baseline_profile.json', model_profile(model, config['image_size']))
    write_json(history_path, history)
    stages = [{'stage': 'baseline', 'checkpoint': str(baseline_path),
               'validation_accuracy': metadata['validation_accuracy'], 'prune_ratio': 0.0}]
    manifest = metadata.get('pruning_manifest', {})
    for ratio in config['prune_schedule']:
        label = f'pruned_{round(100 * ratio):02d}'
        stage_path = artifact_dir / (label + '.pt')
        if skip_existing and stage_path.exists():
            model, metadata = load_checkpoint(stage_path)
            manifest = metadata['pruning_manifest']
            model.to(device, memory_format=torch.channels_last)
        else:
            model, manifest, changes = prune_model(model, ratio, manifest)
            model.to(device, memory_format=torch.channels_last)
            metadata = {**metadata, 'prune_ratio': ratio, 'pruning_manifest': manifest}
            write_json(result_dir / (label + '_changes.json'), changes)
            before_acc = accuracy(model, val_batches, device)
            print(f'{label} before_recovery_validation_accuracy={before_acc:.6f}', flush=True)
            metadata = fit_phase(model, train_batches, val_batches, device, config['recovery_epochs'],
                                 config['recovery_lr'], config['weight_decay'], label,
                                 stage_path, metadata, history)
            metadata['before_recovery_validation_accuracy'] = before_acc
            save_checkpoint(stage_path, model, metadata)
        stages.append({'stage': label, 'checkpoint': str(stage_path),
                       'validation_accuracy': metadata['validation_accuracy'], 'prune_ratio': ratio})
        write_json(result_dir / (label + '_profile.json'), model_profile(model, config['image_size']))
        write_json(result_dir / 'training_history.json', history)
        write_json(result_dir / 'training_stages.json', stages)
    if history:
        with (result_dir / 'training_history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    write_json(result_dir / 'training_stages.json', stages)
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/hw2_full.json')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--results', default='results/hw2_full')
    parser.add_argument('--artifacts', default='artifacts/hw2_full')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--baseline-checkpoint')
    parser.add_argument('--resume', action='store_true', help='Пропустить уже сохранённые полные стадии.')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    torch.hub.set_dir(str(Path(args.data_dir).resolve() / 'torch-cache'))
    train_experiment(config, args.data_dir, args.results, args.artifacts, args.device,
                     args.baseline_checkpoint, args.resume)


if __name__ == '__main__':
    # Этот guard нужен в том числе для DataLoader с multiprocessing на macOS.
    main()
