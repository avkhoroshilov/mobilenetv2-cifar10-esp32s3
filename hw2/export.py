"""Экспорт FP32 и статическая INT8-квантизация для сопоставимого CPU-эксперимента.

ONNX Runtime используется для ВСЕХ измеряемых CPU-вариантов. Формат QDQ хранит
INT8-веса и параметры калибровки активаций. Он не является прошивкой ESP32;
отдельный экспорт ESP-DL реализован в export_espdl.py.
"""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from .common import file_sha256, write_json
from .model import load_checkpoint


def make_session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def export_fp32(checkpoint, destination, verification_input, opset=17):
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    model, metadata = load_checkpoint(checkpoint)
    x = verification_input[:min(4, len(verification_input))].cpu()
    raw = destination.with_name(destination.stem + '_unoptimized.onnx')
    torch.onnx.export(model, x, raw, input_names=['images'], output_names=['logits'],
                      dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(onnx.load(raw))
    # Слияние BN и shape inference выполняются ДО quantize_static для обоих вариантов.
    quant_pre_process(str(raw), str(destination), skip_symbolic_shape=True)
    session = make_session(destination)
    with torch.inference_mode():
        reference = model(x).numpy()
    actual = session.run(None, {'images': x.numpy()})[0]
    np.testing.assert_allclose(actual, reference, rtol=2e-3, atol=2e-4)
    if not np.array_equal(actual.argmax(1), reference.argmax(1)):
        raise RuntimeError('Экспорт FP32 изменил классы на контрольных входах.')
    return {'path': str(destination), 'bytes': destination.stat().st_size,
            'sha256': file_sha256(destination), 'max_export_abs_error': float(np.abs(actual-reference).max()),
            'checkpoint_metadata': metadata}


class CIFARCalibrationReader(CalibrationDataReader):
    def __init__(self, batches):
        self.batches = batches
        self.iterator = iter(batches)
        self.index = 0
        self.end = len(batches)

    def __len__(self):
        return len(self.batches)

    def set_range(self, start_index, end_index):
        # ORT 1.20.1 умеет обновлять histogram по частям через strided calibration.
        # Последовательные диапазоны продолжают тот же iterator, не копируя весь набор.
        if start_index != self.index:
            self.iterator = itertools.islice(iter(self.batches), start_index, None)
            self.index = start_index
        self.end = end_index

    def get_next(self):
        if self.index >= self.end:
            return None
        try:
            images, _ = next(self.iterator)
        except StopIteration:
            return None
        self.index += 1
        return {'images': images.numpy().astype(np.float32, copy=False)}

    def rewind(self):
        self.iterator = iter(self.batches)
        self.index = 0
        self.end = len(self.batches)


def quantize_model(source, destination, calibration_batches, method='MinMax', per_channel=False):
    method_enum = getattr(CalibrationMethod, method)
    quantize_static(
        str(source), str(destination), CIFARCalibrationReader(calibration_batches),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=per_channel, calibrate_method=method_enum,
        op_types_to_quantize=['Conv', 'Gemm', 'MatMul', 'Add', 'Clip', 'GlobalAveragePool'],
        extra_options={'ActivationSymmetric': True, 'WeightSymmetric': True,
                       'CalibPercentile': 99.99, 'CalibStridedMinMax': 1},
    )
    graph = onnx.load(destination)
    onnx.checker.check_model(graph)
    coverage = quantization_coverage(graph)
    if coverage['quantized_conv_count'] != coverage['conv_count']:
        raise RuntimeError(f'Часть свёрток осталась с FP32-весами: {coverage}')
    if coverage['int8_weight_elements'] < 1_000_000:
        raise RuntimeError('INT8-весов слишком мало: возможна ошибочная квантизация только головы.')
    return {'method': method, 'per_channel': per_channel, 'calibration_chunk_batches': 1,
            'path': str(Path(destination)), 'bytes': Path(destination).stat().st_size,
            'sha256': file_sha256(destination), **coverage}


def quantization_coverage(graph):
    nodes = {output: node for node in graph.graph.node for output in node.output}
    initializers = {item.name: item for item in graph.graph.initializer}
    convs = quantized = int8_elements = 0
    for node in graph.graph.node:
        if node.op_type == 'Conv':
            convs += 1
            previous = nodes.get(node.input[1])
            if previous is not None and previous.op_type == 'DequantizeLinear':
                value = initializers.get(previous.input[0])
                if value is not None and value.data_type == onnx.TensorProto.INT8:
                    quantized += 1
    for item in graph.graph.initializer:
        if item.data_type == onnx.TensorProto.INT8 and len(item.dims) >= 2:
            int8_elements += int(np.prod(item.dims))
    return {'conv_count': convs, 'quantized_conv_count': quantized, 'int8_weight_elements': int8_elements}


def evaluate_session(session, batches):
    confusion = np.zeros((10, 10), dtype=np.int64)
    for images, labels in batches:
        predictions = session.run(None, {'images': images.numpy()})[0].argmax(1)
        target = labels.numpy()
        confusion += np.bincount(10*target + predictions, minlength=100).reshape(10, 10)
    support = confusion.sum(1)
    true_positive = confusion.diagonal()
    precision = true_positive / np.maximum(confusion.sum(0), 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2*precision*recall / np.maximum(precision+recall, 1e-12)
    return {'accuracy': float(true_positive.sum()/confusion.sum()), 'macro_f1': float(f1.mean()),
            'samples': int(confusion.sum()), 'confusion_matrix': confusion.tolist(),
            'per_class_recall': recall.tolist(), 'per_class_f1': f1.tolist()}
