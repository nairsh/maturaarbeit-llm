"""Measure cross-tokenizer bits per UTF-8 byte on 300 fixed test documents."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from common import save_json, sha256


@torch.inference_mode()
def score_document(model, ids, stride=512, context=1024, device='cuda'):
    # The first token supplies context only.
    previous_end = 1
    nll = 0.0
    count = 0
    # Score each subsequent token exactly once.
    for end in range(1 + stride, len(ids) + stride, stride):
        end = min(end, len(ids))
        begin = max(0, end - context - 1)
        if end <= previous_end:
            break
        x = torch.tensor([ids[begin:end-1]], device=device)
        y = torch.tensor([ids[begin+1:end]], device=device)
        new = end - previous_end
        y[:, :y.shape[1]-new] = -100
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        valid = int((y != -100).sum())
        nll += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                    y.reshape(-1), ignore_index=-100, reduction='sum'))
        count += valid
        previous_end = end
    if count != max(0, len(ids) - 1):
        raise RuntimeError(f'Incomplete document scoring: {count} of {max(0, len(ids) - 1)} tokens')
    return nll, count


def main():
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Pinned local model directory')
    parser.add_argument('--revision', required=True)
    parser.add_argument('--text', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                 dtype=torch.bfloat16, low_cpu_mem_usage=True).cuda().eval()
    total_nll = total_tokens = expected_tokens = total_bytes = docs = 0
    with Path(args.text).open(encoding='utf-8') as input_file:
        for line in input_file:
            if docs == 300:
                break
            text = json.loads(line)['text']
            ids = tokenizer.encode(text, add_special_tokens=False)
            if tokenizer.bos_token_id is not None:
                ids = [tokenizer.bos_token_id] + ids
            nll, count = score_document(model, ids)
            expected_tokens += max(0, len(ids) - 1)
            total_nll += nll
            total_tokens += count
            total_bytes += len(text.encode('utf-8'))
            docs += 1
    if docs != 300 or total_bytes == 0:
        raise ValueError('Expected exactly 300 non-empty documents')
    if total_tokens != expected_tokens:
        raise RuntimeError(f'Incomplete corpus scoring: {total_tokens} of {expected_tokens} tokens')
    result = {'model': args.model, 'revision': args.revision, 'documents': docs,
              'tokens_scored': total_tokens, 'expected_tokens': expected_tokens,
              'utf8_bytes': total_bytes, 'nll_nats': total_nll,
              'bits_per_byte': total_nll / math.log(2) / total_bytes,
              'test_file_sha256': sha256(args.text), 'precision': 'bfloat16',
              'stride': 512, 'context': 1024, 'bos_prepended': tokenizer.bos_token_id is not None,
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'gpu': torch.cuda.get_device_name(), 'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True)}
    save_json(args.out, result)
    print(json.dumps({k: result[k] for k in ('model', 'documents', 'tokens_scored', 'bits_per_byte')}), flush=True)


if __name__ == '__main__':
    main()
