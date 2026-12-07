"""Повтор CPU-замеров готовых моделей на другом компьютере без переобучения."""
import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from .common import environment, file_sha256, write_json


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def benchmark_models(config, records, profiles, quality, inputs, destination):
    destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    for label, item in records.items():
        if file_sha256(item['path']) != item['sha256']:
            raise ValueError(f'Файл {label} изменился после оценки качества.')
    write_json(destination/'benchmark_environment.json',environment())
    raw_dir=destination/'benchmark_raw'; raw_dir.mkdir(exist_ok=True)
    measurements={name:[] for name in records}; execution_order=[]
    for r in range(config['benchmark_rounds']):
        order=list(records); random.Random(config['seed']+r).shuffle(order)
        execution_order.append(order)
        for label in order:
            output=raw_dir/f'{label}_{r}.json'
            command=[sys.executable,'-m','hw2.bench_launcher','--model',records[label]['path'],
                     '--inputs',str(inputs),'--output',str(output),
                     '--threads',str(config['benchmark_threads']),
                     '--warmup',str(config['benchmark_warmup']),
                     '--iterations',str(config['benchmark_iterations'])]
            subprocess.run(command,check=True,capture_output=True,text=True)
            measurements[label].append(json.loads(output.read_text()))
    write_json(destination/'benchmark_order.json',execution_order)
    baseline_accuracy=quality['baseline_fp32']['accuracy']
    baseline_ms=np.median([t for run in measurements['baseline_fp32'] for t in run['latencies_ms']])
    baseline_bytes=records['baseline_fp32']['bytes']; rows=[]; raw_timings=[]
    for label,item in records.items():
        entries=measurements[label]
        timings=[t for run in entries for t in run['latencies_ms']]
        for r,entry in enumerate(entries):
            raw_timings += [{'variant':label,'round':r,'iteration':i,'latency_ms':t}
                            for i,t in enumerate(entry['latencies_ms'])]
        acc=quality[label]['accuracy']; drop=(baseline_accuracy-acc)/baseline_accuracy
        profile=profiles['pruned' if label.startswith('pruned') else 'baseline']
        rows.append({'variant':label,'accuracy_percent':100*acc,
            'macro_f1_percent':100*quality[label]['macro_f1'],
            'relative_accuracy_drop_percent':100*drop,
            'quality_goal_met':drop<=config['max_relative_accuracy_drop'],
            'p50_ms':float(np.median(timings)),'p95_ms':float(np.percentile(timings,95)),
            'speedup_vs_baseline_cpu':float(baseline_ms/np.median(timings)),
            'throughput_images_s':float(1000/np.mean(timings)),
            'peak_rss_process_mib':float(np.median([r['peak_rss_process_bytes'] for r in entries])/2**20),
            'peak_rss_delta_mib':float(np.median([r['peak_rss_above_preload_bytes'] for r in entries])/2**20),
            'onnx_bytes':item['bytes'],'compression_vs_baseline':baseline_bytes/item['bytes'],
            'onnx_alone_below_flash_limit':item['bytes']<=config['flash_bytes'],
            'parameter_count_before_bn_folding':profile['trainable_parameter_count'],
            'mac_per_image':profile['mac_per_image'],
            'measurement_target':'host_cpu_onnxruntime','firmware_fits_flash':'not_measured'})
    write_csv(destination/'comparison.csv',rows)
    write_csv(destination/'latencies.csv',raw_timings)
    write_json(destination/'comparison.json',rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-results',default='results/hw2_linux_control')
    p.add_argument('--results',default='results/hw2_m1_cpu')
    p.add_argument('--inputs',default='artifacts/hw2_linux_control/benchmark_inputs.npz')
    a=p.parse_args(); source=Path(a.source_results); dest=Path(a.results)
    if source.resolve()==dest.resolve():
        raise ValueError('Укажите отдельный каталог для новых CPU-замеров.')
    dest.mkdir(parents=True,exist_ok=True)
    names=['config','model_manifest','actual_profiles','quality']
    files={name:json.loads((source/(name+'.json')).read_text()) for name in names}
    for name,value in files.items(): write_json(dest/(name+'.json'),value)
    write_json(dest/'quality_provenance.json',{'source_results':str(source),
        'note':'Качество взято из оценки готовых моделей; CPU latency и RSS измерены заново.'})
    rows=benchmark_models(files['config'],files['model_manifest'],files['actual_profiles'],
                          files['quality'],a.inputs,dest)
    for row in rows:
        print(f"{row['variant']}: p50={row['p50_ms']:.3f} ms; p95={row['p95_ms']:.3f} ms")


if __name__=='__main__': main()
