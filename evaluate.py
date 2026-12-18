"""Die Qualität eines gespeicherten Modells auf zurückgehaltenen Texten messen.

Jedes Texttoken wird einmal gewertet. Das EOS-Zeichen liefert nur den Kontext.
Bits pro Byte bezieht sich auf den ursprünglichen UTF-8-Text.
Die Auswertung des Teacher-Modells ist noch nicht eingebaut.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import rows, save_json, sha256
from model import GPT, GPTConfig


@torch.no_grad()
def score_document(model, ids, eos, device, stride):
    sequence = [eos] + ids
    previous_end, nll, count = 1, 0., 0
    context = model.config.block_size
    for end in range(1 + stride, len(sequence) + stride, stride):
        end = min(end, len(sequence))
        begin = max(0, end - context - 1)
        new_tokens = end - previous_end
        x = torch.tensor([sequence[begin:end - 1]], device=device)
        y = torch.tensor([sequence[begin + 1:end]], device=device)
        y[:, :y.shape[1] - new_tokens] = -1
        _, loss = model(x, y)
        nll += float(loss) * new_tokens
        count += new_tokens
        previous_end = end
    return nll, count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Gespeicherter Modellstand (latest.pt).')
    p.add_argument('--tokenizer', default='data/tokenizer.json', help='Tokenizer des Trainings.')
    p.add_argument('--raw', default='data/raw', help='Ordner mit den aufgeteilten Rohtexten.')
    p.add_argument('--external-text', help='Externer Testkorpus als JSONL-Datei mit einem Textfeld je Dokument.')
    p.add_argument('--split', choices=['val', 'test'], default='val', help='Validation oder abschliessender Test.')
    p.add_argument('--final-test', action='store_true', help='Den zurückgehaltenen Testteil für die abschliessende Auswertung öffnen.')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='CPU oder NVIDIA-GPU.')
    p.add_argument('--stride', type=int, default=512, help='Anzahl neu gewerteter Tokens pro Textfenster.')
    p.add_argument('--out', required=True, help='JSON-Datei für die Auswertung.')
    args = p.parse_args()
    if args.external_text and not args.final_test:
        p.error('Einen externen Testkorpus nur mit --final-test auswerten.')
    if args.split == 'test' and not args.final_test:
        p.error('Den Testteil bis zum Abschluss der Entwicklung zurückhalten. Erst dann --final-test verwenden.')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if sha256(args.tokenizer) != saved['tokenizer_sha256']:
        raise ValueError('Modellstand und Tokenizer gehören nicht zusammen.')
    model = GPT(GPTConfig(**saved['model_args'])).to(args.device)
    model.load_state_dict(saved['model'])
    model.eval()
    if not 1 <= args.stride <= model.config.block_size:
        p.error('Die Schrittweite muss zwischen 1 und der Kontextlänge des Modells liegen.')
    if args.external_text:
        path = Path(args.external_text)
        texts = (item['text'] for item in rows(path))
        split = 'external'
    else:
        root = Path(args.raw)
        if sha256(root / 'manifest.json') != saved['raw_manifest_sha256']:
            raise ValueError('Die Rohdatenbeschreibung gehört nicht zu diesem Modellstand.')
        manifest = json.loads((root / 'manifest.json').read_text())
        path = root / f'{args.split}.jsonl'
        if sha256(path) != manifest['files'][args.split]:
            raise ValueError('Die Auswertungstexte stimmen nicht mit den gespeicherten Prüfsummen überein.')
        texts = (item['text'] for item in rows(path))
        split = args.split
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos = tokenizer.token_to_id('<|endoftext|>')
    nll, tokens, byte_count, docs = 0., 0, 0, 0
    for text in texts:
        ids = tokenizer.encode(text).ids
        if not ids:
            continue
        loss, n = score_document(model, ids, eos, args.device, args.stride)
        nll += loss
        tokens += n
        byte_count += len(text.encode('utf-8'))
        docs += 1
    if not tokens or not byte_count:
        raise ValueError('Die Auswertungsdaten enthalten keine Tokens.')
    result = {'split': split, 'documents': docs, 'tokens': tokens, 'utf8_bytes': byte_count,
              'nll_nats': nll, 'perplexity': math.exp(min(700, nll / tokens)),
              'bits_per_byte': nll / math.log(2) / byte_count,
              'stride': args.stride, 'context': model.config.block_size,
              'scoring': 'Rohtext; EOS nur als Anfangskontext; kein Chatformat',
              'precision': 'float32', 'checkpoint_sha256': sha256(args.checkpoint),
              'tokenizer_sha256': sha256(args.tokenizer), 'corpus_sha256': sha256(path)}
    save_json(args.out, result)
    print(f'Ausgewertet: {docs} Dokumente, {tokens} Tokens ({split})')
    print(f"Perplexity: {result['perplexity']:.4f} | Bits pro Byte: {result['bits_per_byte']:.4f}")
    print(f'Gespeichert in {args.out}')


if __name__ == '__main__':
    main()
