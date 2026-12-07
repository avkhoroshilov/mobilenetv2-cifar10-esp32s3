import copy

import torch
import pytest
from torchvision.models.mobilenetv2 import InvertedResidual

from hw2.model import make_model, model_profile, save_checkpoint, load_checkpoint, replace_relu6
from hw2.pruning import compact_block, prune_model


def test_compaction_matches_masked_reference_for_residual_and_downsampling():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    for input_channels, output_channels, stride in [(16, 16, 1), (16, 24, 2)]:
        original = InvertedResidual(input_channels, output_channels, stride, 6).eval()
        keep = list(range(0, original.conv[0][0].out_channels, 2))
        reference = copy.deepcopy(original)
        # Эталон оставляет размеры прежними, но выключает удалённые каналы только в project.
        # Compact-версия должна давать тот же результат с меньшими физическими матрицами.
        removed = [i for i in range(original.conv[0][0].out_channels) if i not in keep]
        with torch.no_grad():
            reference.conv[2].weight[:, removed] = 0
        compact = copy.deepcopy(original)
        compact_block(compact, keep)
        x = torch.randn(2, input_channels, 12, 12)
        with torch.no_grad():
            torch.testing.assert_close(compact(x), reference(x), rtol=2e-5, atol=2e-6)
        assert compact.conv[1][0].groups == len(keep)
        assert compact.conv[2].in_channels == len(keep)
        assert compact.out_channels == output_channels


@pytest.mark.parametrize('activation', ['relu6', 'relu'])
def test_hw1_counts_and_checkpoint_roundtrip(tmp_path, activation):
    torch.set_num_threads(1)
    model = make_model(False).eval()
    base = model_profile(model)
    assert base['trainable_parameter_count'] == 2236682
    assert base['mac_per_image'] == 55021952
    pruned, manifest, changes = prune_model(model, .25)
    profile = model_profile(pruned)
    assert profile['trainable_parameter_count'] == 1785474
    assert profile['mac_per_image'] == 43359968
    assert len(changes) == 16
    if activation == 'relu':
        replace_relu6(pruned)
    checkpoint = tmp_path / 'pruned.pt'
    save_checkpoint(checkpoint, pruned, {'pruning_manifest': manifest, 'activation': activation})
    restored, _ = load_checkpoint(checkpoint)
    for key, tensor in pruned.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
    assert sum(isinstance(m,torch.nn.ReLU6) for m in restored.modules()) == (35 if activation=='relu6' else 0)
