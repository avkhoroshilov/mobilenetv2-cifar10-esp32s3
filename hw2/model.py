"""Модель, сохранение checkpoint и подсчёт параметров/MAC по фактическим слоям."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def make_model(pretrained: bool = True) -> nn.Module:
    # Сначала загружаем исходные ImageNet-веса, затем меняем только классификатор.
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, 10)
    return model


def replace_relu6(model: nn.Module) -> None:
    """Явная адаптация активаций для отдельного ESP-DL checkpoint."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.ReLU6):
            setattr(model, name, nn.ReLU(inplace=child.inplace))
        else:
            replace_relu6(child)


def save_checkpoint(path: str | Path, model: nn.Module, metadata: dict) -> None:
    # В файл идут обычные тензоры и JSON-совместимые метаданные, а не pickle объекта модели.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'state_dict': {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        'metadata': metadata,
    }
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    from .pruning import resize_from_manifest
    payload = torch.load(path, map_location='cpu', weights_only=True)
    metadata = payload['metadata']
    model = make_model(pretrained=False)
    if metadata.get('activation', 'relu6') == 'relu':
        replace_relu6(model)
    resize_from_manifest(model, metadata.get('pruning_manifest', {}))
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.eval(), metadata


def model_profile(model: nn.Module, image_size: int = 96) -> dict:
    # MAC считаем для реальных форм после pruning; bias/BN/ReLU/сложения skip не включаем.
    measured = copy.deepcopy(model).cpu().eval()
    handles = []
    records = []
    for name, module in measured.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            def hook(layer, args, output, label=name):
                if isinstance(layer, nn.Conv2d):
                    kernel = layer.kernel_size[0] * layer.kernel_size[1]
                    macs = output.numel() * (layer.in_channels // layer.groups) * kernel
                    kind = 'depthwise' if layer.groups == layer.in_channels and layer.groups > 1 else 'pointwise' if kernel == 1 else 'conv'
                else:
                    macs = output.numel() * layer.in_features
                    kind = 'linear'
                records.append({'name': label, 'kind': kind, 'mac': macs,
                                'output_elements': output.numel(), 'shape': list(output.shape)})
            handles.append(module.register_forward_hook(hook))
    with torch.inference_mode():
        measured(torch.zeros(1, 3, image_size, image_size))
    for handle in handles:
        handle.remove()
    count = sum(p.numel() for p in measured.parameters())
    return {
        'trainable_parameter_count': count,
        'fp32_parameters_bytes': sum(p.numel() * p.element_size() for p in measured.parameters()),
        'mac_per_image': sum(r['mac'] for r in records),
        'largest_conv_output_elements': max(r['output_elements'] for r in records),
        'layers': records,
        'mac_excludes': ['bias', 'BatchNorm', 'activation', 'residual_add', 'pooling', 'preprocessing'],
    }
