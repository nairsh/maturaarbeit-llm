"""Texte aufteilen, einen Tokenizer lernen und Texte in Token-IDs umwandeln.

Mit «demo» lässt sich der Ablauf ohne Download ausprobieren.
Die Schritte «fetch», «tokenizer» und «encode» bereiten die echten Daten vor.
"""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from common import document_key, git_state, rows, save_json, sha256, split_for


def demo(args):
    # Kurze erfundene Texte, damit der ganze Ablauf auf einem Laptop läuft.
    # Diese Daten sind nur zum Ausprobieren und keine Versuchsdaten.
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    raw = root / 'raw'
    raw.mkdir()
    targets = {'train': 64, 'finetune': 4, 'val': 4, 'test': 4}
    documents = {name: [] for name in targets}
    number = 0
    while any(len(documents[name]) < targets[name] for name in targets):
        text = (
            f'Beispiel {number}. Das Modell lernt, das nächste Zeichen vorherzusagen. '
            'Beim Training liest es kurze Texte und passt seine Gewichte an. '
            'Andere Texte bleiben für die spätere Auswertung übrig. '
            'In meiner Maturaarbeit untersuche ich Qualität, Speicher und Geschwindigkeit. '
            'Dieser kleine Text dient nur dazu, den Programmablauf auszuprobieren. '
        )
        key = document_key(text)
        split = split_for(key)
        if len(documents[split]) < targets[split]:
            documents[split].append({'text': text, 'document_sha256': key})
        number += 1
    for name, records in documents.items():
        (raw / f'{name}.jsonl').write_text(
            ''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in records), encoding='utf-8')
    save_json(raw / 'manifest.json', {
        'dataset': 'Erfundene Demotexte; keine Forschungsdaten',
        'documents': {name: len(records) for name, records in documents.items()},
        'files': {name: sha256(raw / f'{name}.jsonl') for name in targets},
    })
    # 256 Byte-Werte und zwei Sonderzeichen; das grosse Modell nutzt 32'000 Tokens.
    train_tokenizer(argparse.Namespace(raw=raw, out=root / 'tokenizer.json',
                                      vocab_size=258, sample_bytes=100_000))
    encode(argparse.Namespace(raw=raw, out=root / 'encoded', tokenizer=root / 'tokenizer.json',
                             train_tokens=8192))
    print(f'Demodaten gespeichert in {root}. Weiter mit den Befehlen in README.md.')


def fetch(args):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    revision = HfApi().dataset_info(args.dataset, revision=args.revision).sha
    targets = dict(train=args.train_bytes, finetune=args.finetune_bytes,
                   val=args.eval_bytes, test=args.eval_bytes)
    sizes = dict.fromkeys(targets, 0)
    counts = dict.fromkeys(targets, 0)
    source = load_dataset(args.dataset, args.config, revision=revision,
                          split='train', streaming=True)
    source = source.shuffle(seed=args.seed, buffer_size=10_000)
    seen = set()
    scanned = 0
    with ExitStack() as stack:
        files = {name: stack.enter_context(open(out / f'{name}.jsonl', 'w', encoding='utf-8'))
                 for name in targets}
        for item in source:
            scanned += 1
            text = item['text']
            key = document_key(text)
            name = split_for(key)
            if not text.strip() or key in seen or sizes[name] >= targets[name]:
                continue
            seen.add(key)
            record = {'document_sha256': key, 'source_id': item.get('id'), 'text': text}
            files[name].write(json.dumps(record, ensure_ascii=False) + '\n')
            sizes[name] += len(text.encode('utf-8'))
            counts[name] += 1
            if sum(counts.values()) % 10_000 == 0:
                print('Gesammelte UTF-8-Bytes:', sizes, flush=True)
            if all(sizes[k] >= targets[k] for k in targets):
                break
    if any(sizes[k] < targets[k] for k in targets):
        raise ValueError(f'Datenquelle vor Erreichen der Zielmengen erschöpft: {sizes}. Dieser Export ist unvollständig.')
    save_json(out / 'manifest.json', {
        'dataset': args.dataset, 'config': args.config, 'revision': revision,
        'seed': args.seed, 'shuffle_buffer': 10_000,
        'selection': 'Erste Dokumente je Datenteil aus gemischter Quelle mit fester Version',
        'split_rule': 'SHA256 des Texts mit vereinheitlichten Leerzeichen; erste 64 Bits modulo 1000; 800/180/10/10',
        'deduplication': 'Gleiche Texte nach Vereinheitlichung der Leerzeichen; ähnliche Texte noch nicht erkannt',
        'utf8_bytes': sizes, 'documents': counts, 'scanned_documents': scanned,
        'files': {k: sha256(out / f'{k}.jsonl') for k in targets}, 'git': git_state(),
    })


def train_tokenizer(args):
    root = Path(args.raw)
    manifest = json.loads((root / 'manifest.json').read_text())
    if sha256(root / 'train.jsonl') != manifest['files']['train']:
        raise ValueError('Die Trainingstexte stimmen nicht mit den gespeicherten Prüfsummen überein.')
    target = Path(args.out)
    if target.exists() or target.with_suffix('.manifest.json').exists():
        raise FileExistsError('Bitte einen neuen Dateipfad verwenden. Der vorhandene Tokenizer wird nicht überschrieben.')
    if not 258 <= args.vocab_size <= 65535:
        raise ValueError('Der Wortschatz muss für die Speicherung als uint16 zwischen 258 und 65535 Einträge haben.')
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    sample = {'documents': 0, 'utf8_bytes': 0}

    def texts():
        for item in rows(root / 'train.jsonl'):
            text = item['text']
            sample['documents'] += 1
            sample['utf8_bytes'] += len(text.encode('utf-8'))
            yield text
            if sample['utf8_bytes'] >= args.sample_bytes:
                break

    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2,
                                  special_tokens=['<|endoftext|>', '<|pad|>'],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(texts(), trainer=trainer)
    target.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(target))
    save_json(target.with_suffix('.manifest.json'), {
        'method': 'Byte-Level-BPE; keine Textnormalisierung; kein zusätzliches Leerzeichen am Anfang',
        'requested_vocab_size': args.vocab_size, 'actual_vocab_size': tokenizer.get_vocab_size(),
        'sample': sample, 'train_sha256': manifest['files']['train'],
        'raw_manifest_sha256': sha256(root / 'manifest.json'),
        'tokenizer_sha256': sha256(target), 'git': git_state(),
    })
    print('Tokenizer gespeichert:', tokenizer.get_vocab_size(), 'Tokens')


def encode(args):
    root, out = Path(args.raw), Path(args.out)
    source = json.loads((root / 'manifest.json').read_text())
    tok_meta = json.loads(Path(args.tokenizer).with_suffix('.manifest.json').read_text())
    if tok_meta['train_sha256'] != source['files']['train'] or tok_meta['tokenizer_sha256'] != sha256(args.tokenizer):
        raise ValueError('Tokenizer und Trainingstexte gehören laut Prüfsummen nicht zusammen.')
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.token_to_id('<|endoftext|>')
    if eos is None or tokenizer.get_vocab_size() > 65535:
        raise ValueError('Der Tokenizer hat kein EOS-Zeichen oder einen zu grossen Wortschatz.')
    totals, file_hashes = {}, {}
    for split in ['train', 'val', 'test']:
        path = root / f'{split}.jsonl'
        if sha256(path) != source['files'][split]:
            raise ValueError(f'Die Texte in {split} stimmen nicht mit den gespeicherten Prüfsummen überein.')
        # EOS am Anfang liefert den Kontext für das erste vorhergesagte Token.
        cap = args.train_tokens + 1 if split == 'train' else None
        count = 1
        with open(out / f'{split}.bin', 'wb') as handle:
            np.array([eos], dtype='<u2').tofile(handle)
            for item in rows(path):
                ids = tokenizer.encode(item['text']).ids + [eos]
                if cap is not None:
                    ids = ids[:cap - count]
                np.array(ids, dtype='<u2').tofile(handle)
                count += len(ids)
                if cap is not None and count == cap:
                    break
        if cap is not None and count < cap:
            raise ValueError(f'Nur {count - 1:,} Trainingstokens vorhanden; benötigt werden {args.train_tokens:,}. Mehr Texte in einen neuen Rohdatenordner laden.')
        totals[split] = count
        file_hashes[split] = sha256(out / f'{split}.bin')
    save_json(out / 'manifest.json', {
        'tokenizer_sha256': sha256(args.tokenizer), 'vocab_size': tokenizer.get_vocab_size(),
        'raw_manifest_sha256': sha256(root / 'manifest.json'),
        'source': source, 'dtype': '<u2', 'tokens': totals, 'files': file_hashes,
        'train_target_tokens': args.train_tokens, 'eos_id': eos, 'git': git_state(),
    })
    print('Gespeicherte Tokenzahlen (mit EOS am Anfang):', totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('demo', help='Kleine Beispieldaten ohne Download vorbereiten.')
    p.add_argument('--out', default='data/demo', help='Neuer Ordner für die Demodaten.')
    p.set_defaults(function=demo)
    p = sub.add_parser('fetch', help='FineWeb-Edu laden und in getrennte Datenteile aufteilen.')
    p.add_argument('--dataset', default='HuggingFaceFW/fineweb-edu')
    p.add_argument('--config', default='sample-10BT')
    p.add_argument('--revision', default='main', help='Die genaue Version wird ermittelt und gespeichert.')
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--out', default='data/raw')
    p.add_argument('--train-bytes', type=int, default=4_000_000_000)
    p.add_argument('--finetune-bytes', type=int, default=500_000_000)
    p.add_argument('--eval-bytes', type=int, default=10_000_000)
    p.set_defaults(function=fetch)
    p = sub.add_parser('tokenizer', help='Wortschatz nur auf den Trainingstexten lernen.')
    p.add_argument('--raw', default='data/raw')
    p.add_argument('--out', default='data/tokenizer.json')
    p.add_argument('--vocab-size', type=int, default=32000)
    p.add_argument('--sample-bytes', type=int, default=100_000_000)
    p.set_defaults(function=train_tokenizer)
    p = sub.add_parser('encode', help='Texte mit dem gespeicherten Tokenizer umwandeln.')
    p.add_argument('--raw', default='data/raw')
    p.add_argument('--tokenizer', default='data/tokenizer.json')
    p.add_argument('--out', default='data/encoded')
    p.add_argument('--train-tokens', type=int, default=600_000_000)
    p.set_defaults(function=encode)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, int) and key != 'seed' and value <= 0:
            parser.error(f'{key} muss positiv sein')
    args.function(args)


if __name__ == '__main__':
    main()
