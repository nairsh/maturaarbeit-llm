"""Paired sequence-level distillation: prepare token IDs and train one branch.

Only continuation tokens contribute to loss. Both branches use identical
prefixes, example order, token budget and starting model weights.
"""
import argparse
import dataclasses
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from common import save_json, sha256


def prepare(args):
    source = Path(args.source)
    completion = json.loads((source / 'complete.json').read_text())
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if sha256(args.tokenizer) != json.loads((source / 'settings.json').read_text())['tokenizer_sha256']:
        raise ValueError('Dataset tokenizer mismatch')
    for branch in ('control', 'teacher'):
        if sha256(source / f'{branch}.jsonl') != completion['files'][branch]:
            raise ValueError(f'{branch} source hash mismatch')
    out = Path(args.out)
    if out.exists():
        if any(out.iterdir()):
            raise FileExistsError('Prepared output directory is not empty')
    else:
        out.mkdir(parents=True)
    files = {name: (source / f'{name}.jsonl').open() for name in ('control', 'teacher')}
    records = []
    target_totals = {'control': 0, 'teacher': 0}
    outputs = {name: (out / f'{name}.bin').open('wb') for name in files}
    try:
        for i, pair in enumerate(zip(*files.values(), strict=True)):
            rows = [json.loads(line) for line in pair]
            if rows[0]['id'] != rows[1]['id'] or rows[0]['prefix'] != rows[1]['prefix']:
                raise ValueError(f'Unpaired row {i}')
            if rows[0]['student_target_tokens'] != rows[1]['student_target_tokens']:
                raise ValueError(f'Target count mismatch at row {i}')
            prefix = tokenizer.encode(rows[0]['prefix']).ids
            if not prefix:
                raise ValueError(f'Empty prefix at row {i}')
            expected = rows[0]['student_target_tokens']
            if len(prefix) > args.max_prefix_tokens:
                raise ValueError(f'Prefix exceeds cap at row {i}')
            record = {'id': rows[0]['id'], 'prefix_tokens': len(prefix), 'target_tokens': expected}
            for branch, row in zip(files, rows):
                target = tokenizer.encode(row['continuation']).ids
                if len(target) != expected:
                    raise ValueError(f'{branch} target retokenization mismatch at row {i}')
                seq = np.asarray([args.eos_id] + prefix + target, dtype='<u2')
                if len(seq) - 1 > args.context:
                    raise ValueError(f'Context exceeds cap at row {i}')
                record[f'{branch}_offset'] = outputs[branch].tell() // 2
                seq.tofile(outputs[branch])
                target_totals[branch] += len(target)
            records.append(record)
    finally:
        for f in (*files.values(), *outputs.values()):
            f.close()
    if len(records) != completion['requests'] - completion['rejected']:
        raise ValueError('Example count differs from generation record')
    if target_totals['control'] != completion['accepted_student_tokens']:
        raise ValueError('Target count differs from generation record')
    with (out / 'index.jsonl').open('w') as f:
        for row in records:
            f.write(json.dumps(row) + '\n')
    save_json(out / 'manifest.json', {
        'source': str(source), 'source_complete_sha256': sha256(source / 'complete.json'),
        'tokenizer_sha256': sha256(args.tokenizer), 'eos_id': args.eos_id,
        'context': args.context, 'examples': len(records), 'target_tokens': target_totals,
        'format': 'uint16 little endian; each row is EOS + prefix + continuation; targets only after prefix',
        'files': {name: sha256(out / f'{name}.bin') for name in outputs},
        'index_sha256': sha256(out / 'index.jsonl'),
    })
    print(json.dumps({'examples': len(records), 'target_tokens': target_totals}), flush=True)


def batch(data, rows, indices, branch, device, eos_id, loss_on_prefix=False):
    import torch
    selected = [rows[int(i)] for i in indices]
    length = max(r['prefix_tokens'] + r['target_tokens'] for r in selected)
    x = np.full((len(selected), length), eos_id, dtype=np.int64)
    y = np.full((len(selected), length), -1, dtype=np.int64)
    for j, r in enumerate(selected):
        n = r['prefix_tokens'] + r['target_tokens']
        offset = r[f'{branch}_offset']
        seq = data[offset:offset + n + 1].astype(np.int64)
        x[j, :n] = seq[:-1]
        first_target = 0 if loss_on_prefix else r['prefix_tokens']
        y[j, first_target:n] = seq[first_target + 1:n + 1]
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
            sum(r['target_tokens'] for r in selected),
            sum(r['prefix_tokens'] for r in selected))


def train(args):
    import torch
    from model import GPT, GPTConfig
    root, out = Path(args.data), Path(args.out)
    manifest = json.loads((root / 'manifest.json').read_text())
    if sha256(root / 'index.jsonl') != manifest['index_sha256'] or sha256(root / f'{args.branch}.bin') != manifest['files'][args.branch]:
        raise ValueError('Prepared data hash mismatch')
    if sha256(args.tokenizer) != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for main experiment')
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Output directory is not empty')
    out.mkdir(parents=True, exist_ok=True)
    base = torch.load(args.base, map_location='cpu', weights_only=True)
    if base['tokenizer_sha256'] != manifest['tokenizer_sha256']:
        raise ValueError('Base checkpoint tokenizer mismatch')
    rows = [json.loads(s) for s in (root / 'index.jsonl').open()]
    data = np.memmap(root / f'{args.branch}.bin', dtype='<u2', mode='r')
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = GPT(GPTConfig(**base['model_args'])).to('cuda')
    model.load_state_dict(base['model'])
    optimizer = model.configure_optimizers(args.weight_decay, args.learning_rate, (0.9, 0.95), 'cuda')
    if args.init_optimizer_from_base and not args.resume:
        optimizer.load_state_dict(base['optimizer'])
    order = np.random.default_rng(seed).permutation(len(rows))
    bps = args.batch_size * args.gradient_accumulation
    max_steps = math.ceil(len(rows) / bps)
    stop_step = min(max_steps, args.stop_after) if args.stop_after else max_steps
    step, examples_seen, tokens_seen, prefix_tokens_seen, best_val = 0, 0, 0, 0, float('inf')
    checkpoint = out / 'latest.pt'
    if args.resume:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['branch'] != args.branch or saved['seed'] != seed or saved['data_manifest_sha256'] != sha256(root / 'manifest.json') or saved['base_sha256'] != sha256(args.base):
            raise ValueError('Resume metadata mismatch')
        prior_settings = json.loads((out / 'setup.json').read_text())['settings']
        for key in ('init_optimizer_from_base', 'loss_on_prefix', 'no_warmup', 'learning_rate', 'min_lr'):
            if prior_settings.get(key, False) != getattr(args, key):
                raise ValueError(f'Resume setting differs: {key}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step, examples_seen, tokens_seen, best_val = (saved[k] for k in ('completed_steps', 'examples_seen', 'target_tokens_seen', 'best_val_loss'))
        prefix_tokens_seen = saved.get('prefix_tokens_seen', 0)
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if args.no_warmup:
        args.warmup_steps = 0
    settings = {k: getattr(args, k) for k in ('branch', 'seed', 'batch_size', 'gradient_accumulation', 'learning_rate', 'min_lr', 'warmup_steps', 'weight_decay', 'grad_clip', 'eval_interval', 'eval_batches', 'checkpoint_interval', 'init_optimizer_from_base', 'loss_on_prefix', 'no_warmup')}
    if not args.resume:
        save_json(out / 'setup.json', {'settings': settings, 'base_sha256': sha256(args.base),
                  'data_manifest_sha256': sha256(root / 'manifest.json'), 'model_args': base['model_args'],
                  'examples': len(rows), 'max_steps': max_steps, 'teacher_provenance': args.teacher_provenance,
                  'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                                  'gpu': torch.cuda.get_device_name(), 'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True)}})
        (out / 'packages.txt').write_text(subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True))

    val = np.memmap(args.val_data, dtype='<u2', mode='r')
    val_starts = np.arange(min(args.eval_batches * args.batch_size, (len(val)-1) // model.config.block_size)) * model.config.block_size

    @torch.no_grad()
    def validate():
        model.eval()
        losses = []
        for offset in range(0, len(val_starts), args.batch_size):
            starts = val_starts[offset:offset + args.batch_size]
            x = torch.from_numpy(np.stack([val[s:s+model.config.block_size] for s in starts]).astype(np.int64)).cuda()
            y = torch.from_numpy(np.stack([val[s+1:s+model.config.block_size+1] for s in starts]).astype(np.int64)).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses.append((float(loss), len(starts)))
        model.train()
        return sum(v*n for v,n in losses) / sum(n for _,n in losses)

    def save():
        payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'model_args': base['model_args'],
                   'config': base['config'], 'branch': args.branch, 'seed': seed, 'completed_steps': step,
                   'examples_seen': examples_seen, 'target_tokens_seen': tokens_seen,
                   'prefix_tokens_seen': prefix_tokens_seen, 'best_val_loss': best_val,
                   'base_sha256': sha256(args.base), 'data_manifest_sha256': sha256(root / 'manifest.json'),
                   'tokenizer_sha256': manifest['tokenizer_sha256'], 'raw_manifest_sha256': base['raw_manifest_sha256'],
                   'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        tmp = out / 'latest.tmp'
        torch.save(payload, tmp)
        tmp.replace(checkpoint)

    model.train()
    started = time.perf_counter()
    with (out / 'metrics.jsonl').open('a') as metrics:
        while step < stop_step:
            t0 = time.perf_counter()
            lr = args.min_lr + 0.5 * (1 + math.cos(math.pi * min(1, max(0, step-args.warmup_steps) / max(1, max_steps-args.warmup_steps)))) * (args.learning_rate-args.min_lr)
            if step < args.warmup_steps:
                lr = args.learning_rate * (step+1) / args.warmup_steps
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            count = min(bps, len(rows) - examples_seen)
            loss_sum, targets, prefixes = 0., 0, 0
            step_targets = sum(rows[int(i)]['target_tokens'] +
                               (rows[int(i)]['prefix_tokens'] if args.loss_on_prefix else 0)
                               for i in order[examples_seen:examples_seen+count])
            for start in range(0, count, args.batch_size):
                ids = order[examples_seen+start:examples_seen+min(start+args.batch_size, count)]
                x, y, n, p = batch(data, rows, ids, args.branch, 'cuda', manifest['eos_id'], args.loss_on_prefix)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, loss = model(x, y)
                # Loss is averaged over unmasked positions; weight each micro-batch
                # by its loss-token count, while the 50M budget counts continuations only.
                loss_tokens = n + (p if args.loss_on_prefix else 0)
                (loss * loss_tokens / step_targets).backward()
                loss_sum += float(loss.detach()) * loss_tokens
                targets += n
                prefixes += p
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            optimizer.step()
            torch.cuda.synchronize()
            step += 1
            examples_seen += count
            tokens_seen += targets
            prefix_tokens_seen += prefixes
            rec = {'step': step, 'examples_seen': examples_seen, 'target_tokens_seen': tokens_seen,
                   'prefix_tokens_seen': prefix_tokens_seen,
                   'train_loss': loss_sum/step_targets, 'learning_rate': lr, 'grad_norm': grad_norm,
                   'step_seconds': time.perf_counter()-t0, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()}
            if step % args.eval_interval == 0 or step == stop_step:
                rec['val_loss'] = validate()
                rec['val_perplexity'] = math.exp(rec['val_loss'])
                best_val = min(best_val, rec['val_loss'])
            if step % args.checkpoint_interval == 0 or step == stop_step:
                save()
            metrics.write(json.dumps(rec) + '\n')
            metrics.flush()
            if step % 100 == 0 or step == stop_step:
                print(json.dumps(rec), flush=True)
    save()
    save_json(out / 'complete.json' if step == max_steps else out / 'pilot.json', {'branch': args.branch, 'seed': seed, 'steps': step, 'examples': examples_seen,
              'target_tokens': tokens_seen, 'wall_seconds': time.perf_counter()-started,
              'checkpoint_sha256': sha256(checkpoint), 'metrics_sha256': sha256(out / 'metrics.jsonl')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--source', required=True)
    a.add_argument('--tokenizer', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--context', type=int, default=1024)
    a.add_argument('--max-prefix-tokens', type=int, default=512)
    a.add_argument('--eos-id', type=int, default=0)
    b = sub.add_parser('train')
    b.add_argument('--data', required=True)
    b.add_argument('--base', required=True)
    b.add_argument('--tokenizer', required=True)
    b.add_argument('--val-data', required=True)
    b.add_argument('--branch', choices=['control', 'teacher'], required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--seed', type=int, default=1337)
    b.add_argument('--batch-size', type=int, default=8)
    b.add_argument('--gradient-accumulation', type=int, default=4)
    b.add_argument('--learning-rate', type=float, default=0.0001)
    b.add_argument('--min-lr', type=float, default=0.00001)
    b.add_argument('--warmup-steps', type=int, default=100)
    b.add_argument('--weight-decay', type=float, default=0.1)
    b.add_argument('--grad-clip', type=float, default=1.0)
    b.add_argument('--eval-interval', type=int, default=250)
    b.add_argument('--eval-batches', type=int, default=20)
    b.add_argument('--checkpoint-interval', type=int, default=500)
    b.add_argument('--teacher-provenance', default='OpenRouter deepseek/deepseek-v4-flash-0731, streamlake/fp8, reasoning disabled')
    b.add_argument('--resume', action='store_true')
    b.add_argument('--stop-after', type=int)
    b.add_argument('--init-optimizer-from-base', action='store_true')
    b.add_argument('--loss-on-prefix', action='store_true')
    b.add_argument('--no-warmup', action='store_true')
    args = p.parse_args()
    (prepare if args.action == 'prepare' else train)(args)


if __name__ == '__main__':
    main()
