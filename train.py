"""Das GPT-Modell auf einer GPU oder zum Ausprobieren auf der CPU trainieren.

Ein Checkpoint speichert Gewichte, Optimizer und Zufallszustand zum Fortsetzen.
Mit --stop-after lässt sich ein Lauf nach wenigen Schritten unterbrechen.
"""
import argparse
import dataclasses
import json
import math
import os
import platform
import signal
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from common import git_state, save_json, sha256
from model import GPT, GPTConfig


def learning_rate(step, cfg):
    warmup = cfg['warmup_steps']
    if step < warmup:
        return cfg['learning_rate'] * (step + 1) / max(1, warmup)
    ratio = min(1, (step - warmup) / max(1, cfg['max_steps'] - warmup))
    return cfg['min_lr'] + .5 * (1 + math.cos(math.pi * ratio)) * (cfg['learning_rate'] - cfg['min_lr'])


def batch(data, block_ids, block_size, device):
    # Das Ziel y ist um ein Token verschoben: Aus x soll das nächste Token folgen.
    starts = np.asarray(block_ids) * block_size
    x = torch.from_numpy(np.stack([data[i:i + block_size] for i in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + block_size + 1] for i in starts]).astype(np.int64))
    return x.to(device), y.to(device)


def atomic_checkpoint(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pretrain.json', help='JSON-Datei mit den Trainingseinstellungen.')
    parser.add_argument('--data', default='data/encoded', help='Ordner mit den vorbereiteten Token-IDs.')
    parser.add_argument('--out', required=True, help='Ordner für Modellstände und Trainingsverlauf.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='CPU für die Demo, CUDA für die NVIDIA-GPU.')
    parser.add_argument('--resume', action='store_true', help='Den letzten Modellstand im Ausgabeordner fortsetzen.')
    parser.add_argument('--stop-after', type=int, help='Nach dieser Anzahl zusätzlicher Trainingsschritte speichern und stoppen.')
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after <= 0:
        parser.error('--stop-after muss positiv sein')
    cfg = json.loads(Path(args.config).read_text())
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Keine CUDA-GPU gefunden. Für die kleine Demo --device cpu verwenden.')
    if args.device == 'cuda' and cfg['precision'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Diese GPU unterstützt die eingestellte BF16-Präzision nicht.')
    data_root, out = Path(args.data), Path(args.out)
    manifest_path = data_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if cfg['model']['vocab_size'] != manifest['vocab_size']:
        raise ValueError('Die Wortschatzgrösse in der Konfiguration passt nicht zum Tokenizer.')
    for split in ['train', 'val']:
        if sha256(data_root / f'{split}.bin') != manifest['files'][split]:
            raise ValueError(f'Die Daten in {split} wurden nach der Umwandlung verändert.')
    data = {k: np.memmap(data_root / f'{k}.bin', dtype='<u2', mode='r') for k in ['train', 'val']}
    block = cfg['model']['block_size']
    nblocks = {k: (len(v) - 1) // block for k, v in data.items()}
    if min(nblocks.values()) < 1:
        raise ValueError('Zu wenig Daten für einen vollständigen Textabschnitt.')
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Der Ausgabeordner ist nicht leer. --resume oder einen neuen Ordner verwenden.')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get('cpu_threads', 4))
    torch.manual_seed(cfg['seed'])
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    model = GPT(GPTConfig(**cfg['model'])).to(args.device)
    optimizer = model.configure_optimizers(cfg['weight_decay'], cfg['learning_rate'], (0.9, 0.95), args.device)
    order = np.random.default_rng(cfg['seed']).permutation(nblocks['train'])
    effective_batch = cfg['batch_size'] * cfg['gradient_accumulation']
    tokens_per_step = effective_batch * block
    step = 0
    best = float('inf')
    checkpoint_path = out / 'latest.pt'
    if args.resume:
        # Der eingeschränkte PyTorch-Lader liest die selbst gespeicherten Modellstände.
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if saved['config'] != cfg or saved['data_manifest_sha256'] != sha256(manifest_path):
            raise ValueError('Zum Fortsetzen müssen Konfiguration und Daten gleich bleiben.')
        if saved['device_type'] != args.device:
            raise ValueError('Den Lauf auf demselben Gerätetyp fortsetzen (CPU oder CUDA).')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step, best = saved['completed_steps'], saved['best_val_loss']
        torch.set_rng_state(saved['cpu_rng'])
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        # Nach einem Abbruch können Messwerte neuer sein als der letzte Modellstand.
        # Diese Einträge entfernen, bevor der Lauf fortgesetzt wird.
        metrics_path = out / 'metrics.jsonl'
        if metrics_path.exists():
            committed = []
            for line in metrics_path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record['step'] <= step:
                    committed.append(json.dumps(record))
            metrics_path.write_text(''.join(line + '\n' for line in committed))
    started_at = step
    stop_at = min(cfg['max_steps'], step + args.stop_after) if args.stop_after else cfg['max_steps']
    dtype = {'bfloat16': torch.bfloat16, 'float32': torch.float32}[cfg['precision']]

    def autocast():
        return torch.autocast('cuda', dtype=dtype) if args.device == 'cuda' and dtype != torch.float32 else nullcontext()

    environment = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'parameters_total': sum(p.numel() for p in model.parameters()),
        'tokens_per_optimizer_step': tokens_per_step, 'config': cfg,
        'data_manifest_sha256': sha256(manifest_path), 'git': git_state(),
        'started_from_step': step,
    }
    if args.device == 'cuda':
        environment['nvidia_smi'] = subprocess.check_output(['nvidia-smi'], text=True)
    save_json(out / f'environment-step-{step}.json', environment)
    (out / f'packages-step-{step}.txt').write_text(subprocess.check_output(
        [__import__('sys').executable, '-m', 'pip', 'freeze'], text=True))
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        print('Abbruch angefordert. Der aktuelle Schritt wird beendet und gespeichert.', flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    @torch.no_grad()
    def validate():
        model.eval()
        losses = []
        for start in range(0, min(cfg['eval_batches'] * cfg['batch_size'], nblocks['val']), cfg['batch_size']):
            ids = np.arange(start, min(start + cfg['batch_size'], nblocks['val']))
            x, y = batch(data['val'], ids, block, args.device)
            with autocast():
                _, loss = model(x, y)
            losses.append((float(loss), len(ids)))
        model.train()
        return sum(loss * n for loss, n in losses) / sum(n for _, n in losses)

    def checkpoint():
        atomic_checkpoint(checkpoint_path, {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'config': cfg, 'model_args': dataclasses.asdict(model.config),
            'completed_steps': step, 'processed_target_tokens': step * tokens_per_step,
            'best_val_loss': best, 'data_manifest_sha256': sha256(manifest_path),
            'tokenizer_sha256': manifest['tokenizer_sha256'], 'git': git_state(),
            'raw_manifest_sha256': manifest['raw_manifest_sha256'],
            'cpu_rng': torch.get_rng_state(), 'device_type': args.device,
            'cuda_rng': torch.cuda.get_rng_state_all() if args.device == 'cuda' else [],
        })
        interval = cfg.get('archive_interval', 1000)
        if interval and step % interval == 0:
            milestone = out / f'checkpoint-step-{step}.pt'
            if not milestone.exists():
                os.link(checkpoint_path, milestone)

    model.train()
    clock_start = time.perf_counter()
    with open(out / 'metrics.jsonl', 'a') as metrics:
        while step < stop_at and not interrupted:
            if args.device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            timer = time.perf_counter()
            rate = learning_rate(step, cfg)
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.
            # Mehrere kleine Batches ergeben zusammen einen Trainingsschritt.
            for micro in range(cfg['gradient_accumulation']):
                offset = step * effective_batch + micro * cfg['batch_size']
                ids = order[(offset + np.arange(cfg['batch_size'])) % len(order)]
                x, y = batch(data['train'], ids, block, args.device)
                with autocast():
                    _, loss = model(x, y)
                train_loss += float(loss.detach()) / cfg['gradient_accumulation']
                (loss / cfg['gradient_accumulation']).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            step += 1
            if args.device == 'cuda':
                torch.cuda.synchronize()
            duration = time.perf_counter() - timer
            record = {'step': step, 'processed_target_tokens': step * tokens_per_step,
                      'train_loss': train_loss, 'learning_rate': rate,
                      'step_seconds': duration, 'training_tokens_per_second': tokens_per_step / duration}
            if args.device == 'cuda':
                record['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
                record['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
            if step % cfg['eval_interval'] == 0 or step == stop_at:
                record['val_loss'] = validate()
                record['val_perplexity'] = math.exp(min(700, record['val_loss']))
                best = min(best, record['val_loss'])
            if step % cfg['checkpoint_interval'] == 0 or step == stop_at:
                checkpoint()
            record['invocation_wall_seconds'] = time.perf_counter() - clock_start
            metrics.write(json.dumps(record) + '\n')
            metrics.flush()
            if step % cfg['log_interval'] == 0 or step == stop_at:
                message = (f"Schritt {step}/{cfg['max_steps']} | Trainingsfehler {train_loss:.4f} | "
                           f"{tokens_per_step / duration:.0f} Tokens/s")
                if 'val_loss' in record:
                    message += f" | Validierungsfehler {record['val_loss']:.4f}"
                print(message, flush=True)
        checkpoint()
    save_json(out / 'last_invocation.json', {
        'started_from_step': started_at, 'completed_steps': step,
        'wall_seconds': time.perf_counter() - clock_start,
        'processed_target_tokens_this_invocation': (step - started_at) * tokens_per_step,
        'interrupted': interrupted, 'full_run_complete': step == cfg['max_steps'],
    })


if __name__ == '__main__':
    main()
