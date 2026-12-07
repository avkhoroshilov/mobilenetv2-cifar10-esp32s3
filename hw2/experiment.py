"""Экспорт, выбор PTQ по validation, честное сравнение четырёх вариантов и таблицы."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .common import environment, seed_everything, write_json
from .benchmark import benchmark_models
from .data import load_data, loader
from .export import evaluate_session, export_fp32, make_session, quantize_model
from .model import load_checkpoint, model_profile


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run_experiment(config, data_dir, result_dir, artifact_dir, benchmark=True):
    result_dir, artifact_dir = Path(result_dir), Path(artifact_dir)
    seed_everything(config['seed'], config['torch_threads'])
    existing = json.loads((result_dir/'config.json').read_text())
    if existing != config:
        raise ValueError('Конфигурация отличается от использованной для обучения.')
    data = load_data(data_dir, result_dir, config['seed'], config['image_size'], config['calibration_size'], download=False)
    write_json(result_dir/'benchmark_environment.json', environment())
    validation = loader(data['validation'], config['eval_batch_size'])
    calibration = loader(data['calibration'], 32)
    control, _ = next(iter(calibration))
    np.savez(artifact_dir/'benchmark_inputs.npz', images=control[:16].numpy())
    stages = json.loads((result_dir/'training_stages.json').read_text())
    records, profiles, trials = {}, {}, []
    chosen_stage = stages[-1]
    selected_quantization = None
    for label, checkpoint in [('baseline', stages[0]['checkpoint']), ('pruned', chosen_stage['checkpoint'])]:
        model, metadata = load_checkpoint(checkpoint)
        if metadata['split_sha256'] != data['split']['sha256']:
            raise ValueError('Checkpoint использует другое разбиение.')
        profiles[label] = model_profile(model, config['image_size'])
        destination = artifact_dir/(label+'_fp32.onnx')
        records[label+'_fp32'] = export_fp32(checkpoint, destination, control, config['onnx_opset'])
        float_metrics = evaluate_session(make_session(destination), validation)
        records[label+'_fp32']['validation'] = float_metrics
        # Выбор параметров PTQ происходит ТОЛЬКО по validation. Test пока не открываем.
        best = None
        # Схему весов выбираем на baseline validation, затем применяем ту же к pruned.
        # У depthwise-сетей после слияния BN диапазоны каналов сильно различаются.
        # CPU ORT поддерживает per-channel веса; ESP32-S3 требует отдельного per-tensor экспорта.
        candidates = selected_quantization or [(config['quantization_method'], False),
                                               (config['quantization_method'], True),
                                               ('Percentile', True)]
        for method, per_channel in candidates:
            suffix = 'perchannel' if per_channel else 'pertensor'
            quant_path = artifact_dir/(label+'_int8_'+method.lower()+'_'+suffix+'.onnx')
            info = quantize_model(destination, quant_path, calibration, method=method, per_channel=per_channel)
            val_metrics = evaluate_session(make_session(quant_path), validation)
            trial = {'variant': label, 'method': method, 'per_channel': per_channel,
                     'validation_accuracy': val_metrics['accuracy'],
                     'model_bytes': info['bytes']}
            trials.append(trial); print(json.dumps(trial), flush=True)
            candidate = {**info, 'validation': val_metrics}
            if best is None or val_metrics['accuracy'] > best['validation']['accuracy']:
                best = candidate
            reference = records['baseline_fp32']['validation']['accuracy']
            if best['validation']['accuracy'] >= reference*(1-config['max_relative_accuracy_drop']):
                break
        records[label+'_int8'] = best
        if label == 'baseline':
            selected_quantization = [(best['method'], best['per_channel'])]
    write_csv(result_dir/'quantization_trials.csv', trials)
    write_json(result_dir/'model_manifest.json', records)
    write_json(result_dir/'actual_profiles.json', profiles)
    # После фиксации вариантов оцениваем все четыре модели на одной test-части.
    test_batches = loader(data['test'], config['eval_batch_size'])
    quality = {}
    for label, item in records.items():
        quality[label] = evaluate_session(make_session(item['path']), test_batches)
        print(f'test {label} accuracy={quality[label]["accuracy"]:.6f}', flush=True)
    write_json(result_dir/'quality.json', quality)
    if not benchmark:
        return quality
    # Каждый CPU-замер запускается в отдельном процессе; порядок меняется между раундами.
    return benchmark_models(config, records, profiles, quality,
                            artifact_dir/'benchmark_inputs.npz', result_dir)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/hw2_full.json')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--results', default='results/hw2_full')
    p.add_argument('--artifacts', default='artifacts/hw2_full')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--skip-benchmark',action='store_true')
    mode.add_argument('--benchmark-only',action='store_true')
    args=p.parse_args()
    config=json.loads(Path(args.config).read_text())
    if args.benchmark_only:
        root=Path(args.results)
        if json.loads((root/'config.json').read_text()) != config:
            raise ValueError('Конфигурация отличается от исходного эксперимента.')
        read=lambda name:json.loads((root/(name+'.json')).read_text())
        benchmark_models(config,read('model_manifest'),read('actual_profiles'),read('quality'),
                         Path(args.artifacts)/'benchmark_inputs.npz',root)
    else:
        run_experiment(config, args.data_dir, args.results, args.artifacts, not args.skip_benchmark)


if __name__ == '__main__':
    main()
