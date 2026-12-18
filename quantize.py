"""Export FP16, INT8 and INT4 versions of the original pretraining weights."""
import argparse
import json
from pathlib import Path

import torch
from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
from torchao.quantization.quantize_.workflows.int4.int4_packing_format import Int4PackingFormat

from common import save_json, sha256
from model import GPT, GPTConfig


def eligible(module, name):
    return isinstance(module, torch.nn.Linear) and name != 'lm_head'


def build(checkpoint, variant, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = GPT(GPTConfig(**saved['model_args']))
    model.load_state_dict(saved['model'])
    model.eval().half().to(device)
    if variant == 'int8':
        quantize_(model, Int8WeightOnlyConfig(set_inductor_config=False), filter_fn=eligible)
    elif variant == 'int4':
        # TorchAO's CUDA 4-bit tile kernel takes BF16 source weights. The
        # non-quantized layers and model activations remain FP16.
        for name, module in model.named_modules():
            if eligible(module, name):
                module.weight.data = module.weight.data.bfloat16()
        quantize_(model, Int4WeightOnlyConfig(group_size=128, set_inductor_config=False,
                  int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D),
                  filter_fn=eligible)
    elif variant != 'fp16':
        raise ValueError(variant)
    if model.transformer.wte.weight is not model.lm_head.weight:
        raise RuntimeError('Input/output weight sharing was lost')
    names = [name for name, module in model.named_modules() if eligible(module, name)]
    return model, names, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    import torchao

    for variant in ('fp16', 'int8', 'int4'):
        model, names, saved = build(args.checkpoint, variant, args.device)
        path = out / f'{variant}.pt'
        torch.save({'model': model.state_dict(), 'model_args': saved['model_args'],
                    'variant': variant, 'source_checkpoint_sha256': sha256(args.checkpoint)}, path)
        save_json(out / f'{variant}.json', {
            'variant': variant, 'method': 'post-training weight-only' if variant != 'fp16' else 'FP16 reference',
            'configuration': {'int8': 'symmetric per-row', 'int4': 'groupwise 128, TorchAO tile-packed CUDA; BF16 source-weight cast',
                              'fp16': 'IEEE FP16 weights'}[variant],
            'quantized_linear_layers': names if variant != 'fp16' else [],
            'excluded_layers': ['transformer.wte', 'transformer.wpe', 'lm_head', 'LayerNorm'],
            'activation_dtype': 'float16', 'weight_file_bytes': path.stat().st_size,
            'weight_file_sha256': sha256(path), 'source_checkpoint_sha256': sha256(args.checkpoint),
            'torch': torch.__version__, 'torchao': torchao.__version__,
        })
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        print(variant, path.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
