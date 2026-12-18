"""Measure identical held-out quality and inference workloads for three weight formats."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import rows, save_json, sha256
from evaluate import score_document
from quantize import build


def quality(model, tokenizer, path, external, stride, device):
    eos = tokenizer.token_to_id('<|endoftext|>')
    texts = (item['text'] for item in rows(path))
    nll = tokens = byte_count = docs = 0
    for text in texts:
        ids = tokenizer.encode(text).ids
        if not ids:
            continue
        loss, count = score_document(model, ids, eos, device, stride)
        nll += loss
        tokens += count
        byte_count += len(text.encode('utf-8'))
        docs += 1
    if not tokens or not byte_count:
        raise ValueError('Empty evaluation corpus')
    return {'documents': docs, 'tokens': tokens, 'utf8_bytes': byte_count,
            'nll_nats': nll, 'perplexity': math.exp(min(700, nll / tokens)),
            'bits_per_byte': nll / math.log(2) / byte_count, 'stride': stride,
            'corpus_sha256': sha256(path)}


@torch.inference_mode()
def timed_generation(model, prompt, new_tokens, device):
    torch.cuda.reset_peak_memory_stats(device)
    tokens = prompt.clone()
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(new_tokens):
        logits, _ = model(tokens[:, -model.config.block_size:])
        tokens = torch.cat((tokens, logits[:, -1, :].argmax(-1, keepdim=True)), dim=1)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {'seconds': elapsed, 'generated_tokens': prompt.size(0) * new_tokens,
            'tokens_per_second': prompt.size(0) * new_tokens / elapsed,
            'latency_ms_per_token': elapsed * 1000 / new_tokens,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--fineweb-test', required=True)
    parser.add_argument('--wikitext-test', required=True)
    parser.add_argument('--artifacts', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--input-tokens', type=int, default=128)
    parser.add_argument('--output-tokens', type=int, default=32)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--stride', type=int, default=512)
    args = parser.parse_args()
    if args.repetitions < 5 or min(args.batch_size, args.input_tokens, args.output_tokens, args.stride) < 1:
        parser.error('At least five repetitions and positive workload sizes are required')
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required')
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if sha256(args.tokenizer) != saved['tokenizer_sha256']:
        raise ValueError('Checkpoint/tokenizer mismatch')
    raw = Path(args.fineweb_test)
    raw_manifest = json.loads((raw.parent / 'manifest.json').read_text())
    if sha256(raw) != raw_manifest['files']['test'] or sha256(raw.parent / 'manifest.json') != saved['raw_manifest_sha256']:
        raise ValueError('FineWeb test data/checkpoint mismatch')
    wiki = Path(args.wikitext_test)
    wiki_manifest = json.loads(wiki.with_suffix('.manifest.json').read_text())
    if sha256(wiki) != wiki_manifest['text_sha256']:
        raise ValueError('WikiText test data mismatch')
    prompt_text = next(item['text'] for item in rows(raw) if len(tokenizer.encode(item['text']).ids) >= args.input_tokens)
    prompt_ids = tokenizer.encode(prompt_text).ids[:args.input_tokens]
    prompt = torch.tensor([prompt_ids] * args.batch_size, dtype=torch.long, device='cuda')
    results = {'checkpoint_sha256': sha256(args.checkpoint), 'tokenizer_sha256': sha256(args.tokenizer),
               'workload': {k: getattr(args, k) for k in ('batch_size', 'input_tokens', 'output_tokens', 'warmups', 'repetitions', 'stride')},
               'prompt_document_sha256': sha256(raw), 'gpu': torch.cuda.get_device_name(),
               'torch': torch.__version__, 'cuda': torch.version.cuda, 'variants': {}}
    for variant in ('fp16', 'int8', 'int4'):
        model, _, _ = build(args.checkpoint, variant, 'cuda')
        artifact = json.loads((Path(args.artifacts) / f'{variant}.json').read_text())
        if artifact['source_checkpoint_sha256'] != results['checkpoint_sha256']:
            raise ValueError('Quantized artifact/source mismatch')
        records = []
        for i in range(args.warmups + args.repetitions):
            record = timed_generation(model, prompt, args.output_tokens, 'cuda')
            if i >= args.warmups:
                records.append(record)
        variant_results = {'individual_measurements': records,
                           'median_tokens_per_second': statistics.median(r['tokens_per_second'] for r in records),
                           'stdev_tokens_per_second': statistics.stdev(r['tokens_per_second'] for r in records),
                           'median_latency_ms_per_token': statistics.median(r['latency_ms_per_token'] for r in records),
                           'stdev_latency_ms_per_token': statistics.stdev(r['latency_ms_per_token'] for r in records),
                           'peak_cuda_allocated_bytes': max(r['peak_cuda_allocated_bytes'] for r in records),
                           'weight_file_bytes': artifact['weight_file_bytes'],
                           'fineweb_test': quality(model, tokenizer, raw, False, args.stride, 'cuda'),
                           'wikitext_test': quality(model, tokenizer, wiki, True, args.stride, 'cuda')}
        results['variants'][variant] = variant_results
        save_json(out / f'{variant}.json', variant_results)
        del model
        torch.cuda.empty_cache()
    save_json(out / 'summary.json', results)
    print(json.dumps({k: {'tokens_per_second': v['median_tokens_per_second'],
                          'fineweb_perplexity': v['fineweb_test']['perplexity']}
                      for k, v in results['variants'].items()}))


if __name__ == '__main__':
    main()
