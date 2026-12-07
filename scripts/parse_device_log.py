"""Проверяет UART-фрагмент ESP-EMU и сохраняет метрики только успешного запуска."""
import argparse
import csv
import json
import math
from pathlib import Path


def parse(source, destination):
    text=Path(source).read_text(); destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    if 'HW2_MODEL_TEST_PASSED' not in text or 'HW2_DONE' not in text:
        raise ValueError('Нужны успешный Model.test() и HW2_DONE; неполный запуск не принимается.')
    if 'ESP_ERROR_CHECK failed' in text or 'does not match' in text:
        raise ValueError('В журнале присутствует ошибка контрольных вычислений.')
    records=[json.loads(line) for line in text.splitlines() if line.startswith('{')]
    runs=[r for r in records if 'iteration' in r]
    if [r['iteration'] for r in runs]!=list(range(30)):
        raise ValueError('Ожидались ровно 30 последовательных измерений, 0..29.')
    summary=next(r for r in records if 'p50_us' in r)
    times=sorted(r['inference_us'] for r in runs)
    # Процентили nearest rank: тот же алгоритм, что в C++ firmware/main/main.cpp.
    assert summary['p50_us']==times[math.ceil(.50*len(times))-1]
    assert summary['p95_us']==times[math.ceil(.95*len(times))-1]
    assert summary['samples']==len(runs)
    memory={r['phase']:r for r in records if 'phase' in r}
    predicted=next(r for r in records if 'predicted_class' in r)
    profile=next(line for line in text.splitlines() if '| total ' in line).split('|')
    reported_kb=[float(p.strip().removesuffix('KB')) for p in profile[2:5]]
    data={'source':str(source),'source_kind':'user-provided UART log excerpt',
          'host':'macOS, Apple M1, 16 GB (reported by user)',
          'emulator':'Espressif ESP-EMU browser, workflow version 1.4.0',
          'target':'esp32s3','model_test':'passed','completed':True,
          'prediction':predicted,'sample_count':len(runs),'warmup_count_from_firmware':5,
          'single_control_image_repeated':True,'threads':summary['threads'],
          'p50_us':summary['p50_us'],'p95_us':summary['p95_us'],
          'p50_ms':summary['p50_us']/1000,'p95_ms':summary['p95_us']/1000,
          'minimum_us':min(times),'maximum_us':max(times),'memory':memory,
          'model_profile_kb':dict(zip(['internal_ram','psram','flash'],reported_kb)),
          'profile_note':'ESP-DL memory summary for the model; excludes system-wide code and RAM.',
          'timing_scope':'Emulated esp_timer_get_time duration of model.run only; no logging or preprocessing.',
          'physical_latency_measured':False,'accuracy_dataset_on_emulator_measured':False}
    (destination/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    with (destination/'latencies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['iteration','inference_us']);w.writeheader();w.writerows(runs)
    print(json.dumps({k:data[k] for k in ['model_test','completed','p50_ms','p95_ms','model_profile_kb']},ensure_ascii=False))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log',default='results/hw2_espemu_m1/user_uart_excerpt.log')
    p.add_argument('--results',default='results/hw2_espemu_m1')
    a=p.parse_args();parse(a.log,a.results)
