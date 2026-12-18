"""Post-training int8 weight quantisation (simulated): symmetric, per output channel.

Weights are rounded to 8-bit integers and mapped back to float for inference, so the
accuracy change is exactly what int8 weight storage would cause. BatchNorm statistics
and activations stay in float32.
"""
import copy
import torch


@torch.no_grad()
def quantize_weights_int8(model):
    q = copy.deepcopy(model)
    for m in q.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            w = m.weight
            scale = w.abs().flatten(1).max(1).values.clamp(min=1e-8) / 127.0
            shape = (-1,) + (1,) * (w.dim() - 1)
            m.weight.copy_((w / scale.view(shape)).round().clamp(-127, 127) * scale.view(shape))
    return q


def model_bytes(model, bytes_per_weight):
    n = sum(p.numel() for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))
            for p in [m.weight])
    rest = sum(p.numel() for p in model.parameters()) - n
    return int(n * bytes_per_weight + rest * 4)
