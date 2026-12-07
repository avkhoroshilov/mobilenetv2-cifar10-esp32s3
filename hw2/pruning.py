"""Структурно удаляем внутренние каналы MobileNetV2, сохраняя внешние размеры блоков.

В блоке с расширением связаны четыре набора каналов: выход expand Conv/BN,
depthwise Conv/BN и вход project Conv. Удалять их нужно одним набором индексов.
Project BN и остаточная связь не меняются. Маски нулей здесь не используются.
"""
from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from torchvision.models.mobilenetv2 import InvertedResidual


def _conv(old: nn.Conv2d, inputs=None, outputs=None, depthwise=False) -> nn.Conv2d:
    ins = list(range(old.in_channels)) if inputs is None else list(inputs)
    outs = list(range(old.out_channels)) if outputs is None else list(outputs)
    groups = len(ins) if depthwise else old.groups
    new = nn.Conv2d(len(ins), len(outs), old.kernel_size, old.stride, old.padding,
                    old.dilation, groups, old.bias is not None, old.padding_mode,
                    device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        if depthwise:
            new.weight.copy_(old.weight[outs])
        else:
            new.weight.copy_(old.weight[outs][:, ins])
        if old.bias is not None:
            new.bias.copy_(old.bias[outs])
    return new.train(old.training)


def _bn(old: nn.BatchNorm2d, indices: Iterable[int]) -> nn.BatchNorm2d:
    indices = list(indices)
    reference = old.weight if old.affine else old.running_mean
    new = nn.BatchNorm2d(len(indices), old.eps, old.momentum, old.affine,
                         old.track_running_stats, device=reference.device, dtype=reference.dtype)
    with torch.no_grad():
        if old.affine:
            new.weight.copy_(old.weight[indices]); new.bias.copy_(old.bias[indices])
        if old.track_running_stats:
            new.running_mean.copy_(old.running_mean[indices])
            new.running_var.copy_(old.running_var[indices])
            new.num_batches_tracked.copy_(old.num_batches_tracked)
    return new.train(old.training)


def compact_block(block: InvertedResidual, keep: list[int]) -> None:
    if len(block.conv) != 4:
        raise ValueError('Этот блок не имеет отдельного expand-слоя; он не изменяется.')
    if not keep or len(set(keep)) != len(keep):
        raise ValueError('Индексы сохраняемых каналов должны быть уникальными и непустыми.')
    if min(keep) < 0 or max(keep) >= block.conv[0][0].out_channels:
        raise ValueError('Неверные индексы каналов.')
    # Физически создаём меньшие плотные слои и переносим сохранившиеся обученные веса.
    block.conv[0][0] = _conv(block.conv[0][0], outputs=keep)
    block.conv[0][1] = _bn(block.conv[0][1], keep)
    block.conv[1][0] = _conv(block.conv[1][0], inputs=keep, outputs=keep, depthwise=True)
    block.conv[1][1] = _bn(block.conv[1][1], keep)
    block.conv[2] = _conv(block.conv[2], inputs=keep)


def prune_model(model: nn.Module, prune_ratio: float, manifest: dict | None = None):
    if not 0 <= prune_ratio < 1:
        raise ValueError('prune_ratio должен находиться в [0, 1).')
    new = copy.deepcopy(model).cpu()
    manifest = copy.deepcopy(manifest or {})
    changes = []
    for index, block in enumerate(new.features):
        if not isinstance(block, InvertedResidual) or len(block.conv) != 4:
            continue
        current = block.conv[0][0].out_channels
        original = block.conv[0][0].in_channels * 6
        target = max(8, round(original * (1 - prune_ratio) / 8) * 8)
        if target > current:
            raise ValueError('Нельзя восстановить уже удалённые каналы; начните с исходного checkpoint.')
        previous = manifest.get(str(index), {}).get('kept_original_indices', list(range(original)))
        if len(previous) != current:
            raise ValueError('Manifest не соответствует модели.')
        if target == current:
            continue
        # L1-норма исходящих весов: оценивается вклад каждого внутреннего канала в project Conv.
        # Это эвристика значимости, а не гарантия сохранения accuracy.
        scores = block.conv[2].weight.detach().abs().sum(dim=(0, 2, 3))
        keep = torch.argsort(scores, descending=True, stable=True)[:target].sort().values.tolist()
        compact_block(block, keep)
        manifest[str(index)] = {
            'original_hidden_channels': original,
            'hidden_channels': target,
            'kept_original_indices': [previous[i] for i in keep],
        }
        changes.append({'block': index, 'before': current, 'after': target})
    return new, manifest, changes


def resize_from_manifest(model: nn.Module, manifest: dict) -> None:
    # При загрузке важны формы слоёв: реальные веса затем полностью заменяются из state_dict.
    for label, item in manifest.items():
        block = model.features[int(label)]
        compact_block(block, list(range(item['hidden_channels'])))
