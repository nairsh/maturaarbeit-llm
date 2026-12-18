"""Measure three pinned base models on the same GPU and generation workload."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--input-tokens', type=int, default=128)
    p.add_argument('--output-tokens', type=int, default=32)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--repeats', type=int, default=5)
    a = p.parse_args()
    torch.manual_seed(1337)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True,
                                                 dtype=torch.bfloat16, low_cpu_mem_usage=True).cuda().eval()
    ids = [int((i * 7919 + 7) % len(tokenizer)) for i in range(a.input_tokens)]
    ids = [x if x not in tokenizer.all_special_ids else 17 for x in ids]
    input_ids = torch.tensor([ids], device='cuda')
    runs = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(a.warmups + a.repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=a.output_tokens,
                                    min_new_tokens=a.output_tokens, do_sample=False,
                                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if i >= a.warmups:
            runs.append({'seconds': elapsed, 'tokens_per_second': a.output_tokens / elapsed,
                         'latency_ms_per_token': elapsed * 1000 / a.output_tokens,
                         'output_tokens': output.shape[1] - a.input_tokens})
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    result = {'model': a.model, 'revision': a.revision, 'model_type': model.config.model_type,
              'parameters_total': sum(p.numel() for p in model.parameters()),
              'weight_bytes_in_memory': weights,
              'weight_files_bytes': sum(f.stat().st_size for f in Path(a.model).glob('*.safetensors')),
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
              'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'transformers': __import__('transformers').__version__,
              'python': platform.python_version(), 'nvidia_smi': __import__('subprocess').check_output(['nvidia-smi'], text=True),
              'settings': {'batch': 1, 'input_tokens': a.input_tokens, 'output_tokens': a.output_tokens,
                           'warmups': a.warmups, 'repeats': a.repeats, 'precision': 'bfloat16',
                           'sampling': 'greedy', 'prompt_ids': ids},
              'runs': runs,
              'median_tokens_per_second': statistics.median(x['tokens_per_second'] for x in runs),
              'median_latency_ms_per_token': statistics.median(x['latency_ms_per_token'] for x in runs),
              'range_tokens_per_second': [min(x['tokens_per_second'] for x in runs), max(x['tokens_per_second'] for x in runs)]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('model_type','parameters_total','median_tokens_per_second','median_latency_ms_per_token','peak_cuda_allocated_bytes')}), flush=True)


if __name__ == '__main__':
    main()
