"""Score held-out paired continuations, with loss only on continuation tokens."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from common import save_json, sha256
from model import GPT, GPTConfig


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--base', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--pairs', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    base = torch.load(args.base, map_location='cpu', weights_only=True)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    tokenizer_hash = saved.get('tokenizer_sha256', base['tokenizer_sha256'])
    if sha256(args.tokenizer) != tokenizer_hash:
        raise ValueError('Tokenizer checksum mismatch')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos = tokenizer.token_to_id('<|endoftext|>')
    model = GPT(GPTConfig(**saved.get('model_args', base['model_args']))).cuda()
    model.load_state_dict(saved['model'])
    model.eval()
    nll = 0.0
    token_count = byte_count = pairs_count = 0
    for line in Path(args.pairs).open():
        row = json.loads(line)
        prefix = tokenizer.encode(row['prefix']).ids
        continuation = tokenizer.encode(row['continuation']).ids
        if len(continuation) != row['student_target_tokens']:
            raise ValueError(f'Target count mismatch for {row["id"]}')
        seq = [eos] + prefix + continuation
        if len(seq) - 1 > model.config.block_size:
            raise ValueError(f'Context too long for {row["id"]}')
        x = torch.tensor([seq[:-1]], dtype=torch.long, device='cuda')
        y = torch.tensor([seq[1:]], dtype=torch.long, device='cuda')
        y[:, :len(prefix)] = -1
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(x, y)
        nll += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                    y.reshape(-1), ignore_index=-1, reduction='sum'))
        token_count += len(continuation)
        byte_count += len(row['continuation'].encode('utf-8'))
        pairs_count += 1
    mean_loss = nll / token_count
    result = {'pairs': pairs_count, 'tokens': token_count, 'utf8_bytes': byte_count,
              'nll_nats': nll, 'mean_loss': mean_loss, 'perplexity': math.exp(mean_loss),
              'bits_per_byte': nll / math.log(2) / byte_count,
              'checkpoint_sha256': sha256(args.checkpoint), 'pairs_sha256': sha256(args.pairs),
              'tokenizer_sha256': tokenizer_hash, 'scoring': 'continuation only; EOS and prefix as context'}
    save_json(args.out, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
