"""Rebuild paired continuations from the read-only generation audit database.

The original dataset is never modified. A fixed random held-out set is removed
from both training branches before the binary training data is prepared.
"""
import argparse
import json
import random
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from common import save_json, sha256
from distill_generate import paired_texts, rejection


def leading_space(text):
    return re.match(r'^\s*', text).group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True)
    parser.add_argument('--settings', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    if sha256(args.tokenizer) != json.loads(Path(args.settings).read_text())['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the generation settings')
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(Path(args.settings).read_text())
    filt = SimpleNamespace(**settings)
    tok = Tokenizer.from_file(args.tokenizer)
    db_path = Path(args.db).resolve()
    db = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)
    query = ('SELECT id, document_sha256, prefix, human, teacher_raw '
             'FROM results WHERE rejection IS NULL ORDER BY rowid')
    original_accepted = db.execute('SELECT COUNT(*) FROM results WHERE rejection IS NULL').fetchone()[0]
    counts = {'train_pairs': 0, 'heldout_pairs': 0, 'boundary_fixed_rows': 0,
              'newly_rejected': 0, 'boundary_mismatch_rows': 0,
              'train_target_tokens': 0, 'heldout_target_tokens': 0}
    accepted = []
    try:
        for id_, document_sha256, prefix, human, teacher_raw in db.execute(query):
            if teacher_raw is None:
                raise ValueError(f'Missing teacher_raw for accepted pair {id_}')
            new_teacher = leading_space(human) + teacher_raw.lstrip()
            counts['boundary_fixed_rows'] += new_teacher != teacher_raw
            t, h, n = paired_texts(tok, new_teacher, human, cap=settings['max_target_tokens'])
            if rejection(t, tok.encode(t).ids, filt) or rejection(h, tok.encode(h).ids, filt):
                counts['newly_rejected'] += 1
                continue
            if bool(leading_space(t)) != bool(leading_space(h)):
                counts['boundary_mismatch_rows'] += 1
                raise ValueError(f'Boundary mismatch persists in accepted pair {id_}')
            accepted.append((id_, document_sha256, prefix, t, h, n))
    finally:
        db.close()
    if len(accepted) < 2_000:
        raise ValueError('Too few accepted pairs for the fixed held-out set')
    heldout = set(random.Random(20260925).sample([row[0] for row in accepted], 2_000))
    files = {name: (out / f'{name}.jsonl').open('w', encoding='utf-8') for name in
             ('teacher', 'control', 'heldout_teacher', 'heldout_control')}
    try:
        for id_, document_sha256, prefix, t, h, n in accepted:
            subset = 'heldout_' if id_ in heldout else ''
            counts['heldout_pairs' if subset else 'train_pairs'] += 1
            counts['heldout_target_tokens' if subset else 'train_target_tokens'] += n
            common = {'id': id_, 'document_sha256': document_sha256,
                      'prefix': prefix, 'student_target_tokens': n}
            for branch, continuation in (('teacher', t), ('control', h)):
                files[subset + branch].write(json.dumps({**common, 'continuation': continuation},
                                                  ensure_ascii=False) + '\n')
    finally:
        for file in files.values():
            file.close()
    if counts['heldout_pairs'] != 2_000 or counts['boundary_mismatch_rows']:
        raise ValueError(f'Held-out or boundary check failed: {counts}')
    original_requests = original_accepted
    new_settings = {**settings, 'boundary_rule':
                    "Use the leading whitespace of the original human continuation; prepend it to teacher_raw.lstrip() before re-pairing."}
    save_json(out / 'settings.json', new_settings)
    completion = {
        'requests': original_requests,
        'rejected': counts['newly_rejected'] + counts['heldout_pairs'],
        'accepted_student_tokens': counts['train_target_tokens'],
        'files': {branch: sha256(out / f'{branch}.jsonl') for branch in ('teacher', 'control')},
        'heldout_files': {branch: sha256(out / f'heldout_{branch}.jsonl') for branch in ('teacher', 'control')},
        'heldout_pairs': counts['heldout_pairs'],
        'boundary_fixed_rows': counts['boundary_fixed_rows'],
        'newly_rejected': counts['newly_rejected'],
        'source_db_sha256': sha256(db_path),
        'boundary_mismatch_share': 0.0,
        'counts': counts,
        'heldout_seed': 20260925,
    }
    save_json(out / 'complete.json', completion)
    print(json.dumps(completion, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
