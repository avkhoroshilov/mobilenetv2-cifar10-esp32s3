"""Отдельный ESP32-S3 W8A8 экспорт. Не подменяет CPU ONNX-квантизацию.

ESP-PPQ симулирует арифметику ESP-DL на CPU. Его accuracy и размер .espdl
измеряются отдельно: это ещё не проверка прошивки или времени на плате.
Адаптация ReLU и equalization задаются явно; по умолчанию выключены.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import torch

from .common import environment, file_sha256, seed_everything, write_json
from .data import CLASSES, load_data, loader
from .model import load_checkpoint


def export(checkpoint, output, data_dir, result_dir, config, evaluate=True,
           replace_relu6=False, equalization=False, tqt_steps=0, validation_only=False,
           first_block_int16=False):
    # Необязательные зависимости не нужны для обычного CPU-эксперимента.
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.api.espdl_interface import get_target_platform
    from esp_ppq.executor import TorchExecutor

    seed_everything(config['seed'], config['torch_threads'])
    model, meta = load_checkpoint(checkpoint)
    data = load_data(data_dir, result_dir, config['seed'], config['image_size'],
                     config['calibration_size'], download=False)
    if meta['split_sha256'] != data['split']['sha256']:
        raise ValueError('Checkpoint и calibration используют разные разбиения.')
    calibration = loader(data['calibration'], 32)
    original_validation = meta['validation_accuracy']
    if replace_relu6:
        # Явная модификация активаций, а не незаметная особенность экспорта.
        def replace(parent):
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.ReLU6):
                    setattr(parent, name, torch.nn.ReLU(inplace=child.inplace))
                else:
                    replace(child)
        replace(model)
    from .train import accuracy
    transformed_validation = accuracy(model, loader(data['validation'],64), torch.device('cpu'))
    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = 'kl'
    setting.equalization = equalization
    if equalization:
        setting.equalization_setting.iterations = 4
        setting.equalization_setting.value_threshold = 0.1
        setting.equalization_setting.opt_level = 2
    setting.tqt_optimization = tqt_steps > 0
    if tqt_steps:
        setting.tqt_optimization_setting.steps = tqt_steps
        setting.tqt_optimization_setting.lr = 1e-5
        setting.tqt_optimization_setting.block_size = 4
        setting.tqt_optimization_setting.collecting_device = 'cpu'
    high_precision=[]
    if first_block_int16:
        activation='Relu' if replace_relu6 or meta.get('activation')=='relu' else 'Clip'
        high_precision=[
            '/features/features.0/features.0.0/Conv',
            '/features/features.0/features.0.2/'+activation,
            '/features/features.1/conv/conv.0/conv.0.0/Conv',
            '/features/features.1/conv/conv.0/conv.0.2/'+activation,
            '/features/features.1/conv/conv.1/Conv',
        ]
        for name in high_precision:
            setting.dispatching_table.append(name,get_target_platform('esp32s3',16))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Контрольный образец из calibration включается в .espdl для Model.test().
    control, control_label = data['calibration'][0]
    graph = espdl_quantize_torch(
        model=model, espdl_export_file=str(output), calib_dataloader=calibration,
        calib_steps=math.ceil(len(data['calibration'])/32),
        input_shape=[1, 3, config['image_size'], config['image_size']],
        inputs=[control.unsqueeze(0)], target='esp32s3', num_of_bits=8,
        collate_fn=lambda batch: batch[0].to('cpu'), setting=setting,
        device='cpu', error_report=False, export_test_values=True,
        export_config=True, opset_version=18,
    )
    for name in high_precision:
        if name not in graph.operations:
            raise RuntimeError(f'INT16 dispatch не применён: операция {name} не найдена.')
    info = {'path': str(output), 'bytes': output.stat().st_size,
            'sha256': file_sha256(output), 'checkpoint': str(checkpoint),
            'target': 'esp32s3', 'weights_bits': 'mixed_8_16' if first_block_int16 else 8,
            'activation_bits': 'mixed_8_16' if first_block_int16 else 8,
            'high_precision_operations':high_precision,
            'quantization_scheme':'mixed_INT8_INT16' if first_block_int16 else 'W8A8',
            'calibration_algorithm': 'kl', 'calibration_samples': len(data['calibration']),
            'activation_replacement': replace_relu6 or meta.get('activation') == 'relu',
            'activation': 'relu' if replace_relu6 else meta.get('activation','relu6'),
            'activation_replacement_during_export': replace_relu6, 'equalization': equalization,
            'tqt_steps': tqt_steps, 'torch_threads': torch.get_num_threads(),
            'equalization_settings': {'iterations':4,'value_threshold':0.1,'opt_level':2} if equalization else None,
            'tqt_settings': {'steps':tqt_steps,'lr':1e-5,'block_size':4,'collecting_device':'cpu',
                             'is_scale_trainable':True} if tqt_steps else None,
            'original_fp32_validation_accuracy': original_validation,
            'reference_fp32_validation_accuracy': meta.get('reference_fp32_validation_accuracy',original_validation),
            'transformed_fp32_validation_accuracy': transformed_validation,
            'esp_ppq_version': importlib.metadata.version('esp-ppq'),
            'environment': environment(), 'firmware_build': 'not_measured',
            'wokwi_inference': 'not_measured', 'physical_board_latency': 'not_measured'}
    executor = TorchExecutor(graph=graph, device='cpu')
    with torch.inference_mode():
        control_prediction=int(executor.forward(control.unsqueeze(0))[0].argmax(1).item())
    info['embedded_sample']={'dataset':'CIFAR-10 train','index':data['split']['calibration'][0],
                             'label':control_label,'label_name':CLASSES[control_label],
                             'predicted_class':control_prediction,'prediction_name':CLASSES[control_prediction]}
    if evaluate:
        # Отдельная метрика именно ESP-PPQ, а не перенесённое значение ORT INT8.
        for split in (['validation'] if validation_only else ['validation', 'test']):
            confusion = np.zeros((10,10), dtype=np.int64)
            for index, (images, labels) in enumerate(loader(data[split], 32), 1):
                with torch.inference_mode():
                    predictions = executor.forward(images)[0].argmax(1).cpu().numpy()
                confusion += np.bincount(labels.numpy()*10+predictions, minlength=100).reshape(10,10)
                if index % 100 == 0:
                    print(f'ESP-PPQ {split}: {int(confusion.sum())} images', flush=True)
            tp = confusion.diagonal()
            f1 = 2*tp / np.maximum(confusion.sum(0)+confusion.sum(1), 1)
            info[split] = {'accuracy': float(tp.sum()/confusion.sum()),
                           'macro_f1': float(f1.mean()), 'samples': int(confusion.sum()),
                           'confusion_matrix': confusion.tolist()}
    write_json(output.with_suffix('.metrics.json'), info)
    print(json.dumps({k:v for k,v in info.items() if k != 'environment'}, ensure_ascii=False), flush=True)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='artifacts/espdl/pruned_int8.espdl')
    p.add_argument('--config', default='configs/hw2_full.json')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--results', default='results/hw2_m1')
    p.add_argument('--skip-evaluation', action='store_true')
    p.add_argument('--replace-relu6', action='store_true')
    p.add_argument('--equalization', action='store_true')
    p.add_argument('--tqt-steps', type=int, default=0, help='Шагов оптимизации TQT на каждый блок.')
    p.add_argument('--validation-only', action='store_true')
    p.add_argument('--first-block-int16',action='store_true')
    a=p.parse_args()
    export(a.checkpoint,a.output,a.data_dir,a.results,json.loads(Path(a.config).read_text()),
           not a.skip_evaluation,a.replace_relu6,a.equalization,a.tqt_steps,a.validation_only,a.first_block_int16)


if __name__ == '__main__':
    main()
