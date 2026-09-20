"""Mit einem trainierten Modell eine Textfortsetzung erzeugen."""
import argparse
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import sha256
from model import GPT, GPTConfig


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Gespeicherter Modellstand (latest.pt).')
    parser.add_argument('--tokenizer', default='data/tokenizer.json', help='Tokenizer des Trainings.')
    parser.add_argument('--prompt', default='Das Modell', help='Textanfang für die Fortsetzung.')
    parser.add_argument('--tokens', type=int, default=100, help='Anzahl neuer Tokens.')
    parser.add_argument('--temperature', type=float, default=0.8, help='Kleinere Werte machen die Auswahl weniger zufällig.')
    parser.add_argument('--top-k', type=int, default=40, help='Nur aus den wahrscheinlichsten k Tokens wählen.')
    parser.add_argument('--seed', type=int, default=1337, help='Startwert für die Zufallsauswahl.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='CPU oder NVIDIA-GPU.')
    parser.add_argument('--out', help='Textprobe zusätzlich in dieser Datei speichern.')
    args = parser.parse_args()
    if args.tokens <= 0 or args.top_k <= 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error('Tokens, top-k und Temperatur müssen positiv sein; die Temperatur muss endlich sein.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('Keine CUDA-GPU gefunden. Für den lokalen Versuch --device cpu verwenden.')

    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if sha256(args.tokenizer) != saved['tokenizer_sha256']:
        parser.error('Dieser Tokenizer gehört nicht zum gespeicherten Modell.')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    model = GPT(GPTConfig(**saved['model_args'])).to(args.device)
    model.load_state_dict(saved['model'])
    model.eval()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)

    # Wie bei der Auswertung markiert EOS den Anfang eines neuen Dokuments.
    eos = tokenizer.token_to_id('<|endoftext|>')
    ids = [eos] + tokenizer.encode(args.prompt).ids
    context = torch.tensor([ids], dtype=torch.long, device=args.device)
    generated = model.generate(context, args.tokens, args.temperature, args.top_k)
    text = tokenizer.decode(generated[0].tolist())
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
