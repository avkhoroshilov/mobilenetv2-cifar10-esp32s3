"""Изолированный процесс CPU-бенчмарка. Не импортирует PyTorch и не загружает датасет."""
import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iterations', type=int, default=300)
    args = parser.parse_args()
    # Один и тот же заранее подготовленный набор изображений, batch size 1.
    with np.load(args.inputs) as source:
        images = source['images'].copy()
    batches = [images[i:i+1] for i in range(len(images))]
    process = psutil.Process()
    before = process.memory_info().rss
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(args.model, options, providers=['CPUExecutionProvider'])
    after_load = process.memory_info().rss
    for i in range(args.warmup):
        session.run(None, {'images': batches[i % len(batches)]})
    timings = []
    for i in range(args.iterations):
        started = time.perf_counter_ns()
        output = session.run(None, {'images': batches[i % len(batches)]})[0]
        timings.append((time.perf_counter_ns()-started)/1e6)
    if not np.isfinite(output).all():
        raise RuntimeError('Нечисловые значения выхода.')
    after_inference = process.memory_info().rss
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # На macOS ru_maxrss измеряется в байтах; в Linux — в КиБ.
    peak = int(peak if platform.system() == 'Darwin' else peak*1024)
    peak = max(peak,before,after_load,after_inference)
    result = {'latencies_ms': timings, 'p50_ms': float(np.median(timings)),
              'p95_ms': float(np.percentile(timings, 95)), 'mean_ms': float(np.mean(timings)),
              'throughput_images_s': 1000/float(np.mean(timings)),
              'rss_before_session_bytes': before, 'rss_after_session_bytes': after_load,
              'rss_after_inference_bytes': after_inference,
              'peak_rss_process_bytes': peak, 'peak_rss_above_preload_bytes': max(0, peak-before),
              'threads': args.threads, 'batch_size': 1, 'warmup': args.warmup,
              'iterations': args.iterations, 'runtime': ort.__version__,
              'providers': session.get_providers(), 'platform': platform.platform(),
              'timing_scope': 'ONNX Runtime CPU inference only; no resize, file I/O, or logging',
              'memory_scope': 'RSS процесса на компьютере; не RAM микроконтроллера'}
    Path(args.output).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
