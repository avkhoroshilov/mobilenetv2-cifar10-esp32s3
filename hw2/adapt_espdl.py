"""Отдельное дообучение после ReLU6/ReLU для последующего per-tensor ESP-DL PTQ.

Исходные CPU-checkpoints не перезаписываются. Выбор лучшей эпохи — по validation.
Test здесь вообще не используется. Метаданные сохраняют изменённую активацию.
"""
import argparse
import json
from pathlib import Path

import torch

from .common import choose_device, seed_everything, write_json
from .data import load_data, loader
from .model import load_checkpoint, replace_relu6
from .train import accuracy, fit_phase


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--log',required=True)
    p.add_argument('--config',default='configs/hw2_linux_control.json')
    p.add_argument('--data-dir',default='data')
    p.add_argument('--results',default='results/hw2_linux_control')
    p.add_argument('--device',default='auto')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--epochs',type=int,default=1)
    a=p.parse_args(); config=json.loads(Path(a.config).read_text())
    seed_everything(config['seed'],a.threads); device=choose_device(a.device)
    model,metadata=load_checkpoint(a.checkpoint)
    if metadata.get('activation','relu6')!='relu6':
        raise ValueError('Ожидался исходный checkpoint с ReLU6.')
    data=load_data(a.data_dir,a.results,config['seed'],config['image_size'],config['calibration_size'],False)
    if metadata['split_sha256']!=data['split']['sha256']: raise ValueError('Другое разбиение данных.')
    replace_relu6(model); model.to(device,memory_format=torch.channels_last)
    val=loader(data['validation'],config['eval_batch_size'])
    before=accuracy(model,val,device)
    metadata={**metadata,'activation':'relu','parent_checkpoint':a.checkpoint,
              'reference_fp32_validation_accuracy':metadata['validation_accuracy'],
              'espdl_adaptation':{'epochs':a.epochs,'lr':5e-5,'weight_decay':.0001,'threads':a.threads,
                                  'validation_before_recovery':before,'device':str(device)}}
    print(f'ReLU before recovery validation={before:.6f}',flush=True)
    history=[]
    metadata=fit_phase(model,loader(data['train'],config['batch_size'],0,True,config['seed']),
        val,device,a.epochs,5e-5,.0001,'espdl_relu_recovery',a.output,metadata,history)
    # load_checkpoint проверяет восстановление активации из метаданных.
    restored,restored_meta=load_checkpoint(a.output)
    assert not any(isinstance(m,torch.nn.ReLU6) for m in restored.modules())
    write_json(a.log,{'source':a.checkpoint,'checkpoint':a.output,'metadata':metadata,'history':history})


if __name__=='__main__': main()
