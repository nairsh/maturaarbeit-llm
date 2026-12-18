#!/usr/bin/env python3
"""Resumable, paired FineWeb-Edu teacher corpus generation via OpenRouter.

The target is 50M *student-token* continuation targets, not 50M requests.
Only data/raw/finetune.jsonl is eligible. No request is made until the source,
tokenizer, endpoint and budget have passed preflight checks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

from common import document_key, sha256, split_for

MODEL = 'deepseek/deepseek-v4-flash-0731'
PROVIDER = 'streamlake/fp8'
ENDPOINTS = f'https://openrouter.ai/api/v1/models/{MODEL}/endpoints'
CHAT = 'https://openrouter.ai/api/v1/chat/completions'
CREDITS = 'https://openrouter.ai/api/v1/credits'
SYSTEM = ('Continue the supplied educational text in the same language and style. '
          'Write only the continuation. Do not repeat the supplied text, add a '
          'preamble, or describe your reasoning.')


def now():
    return datetime.now(timezone.utc).isoformat()


def api_key():
    key = os.environ.get('OPENROUTER_API_KEY')
    if key:
        return key
    try:
        key = subprocess.check_output(
            ['security', 'find-generic-password', '-a', 'maturaarbeit',
             '-s', 'openrouter-maturaarbeit', '-w'],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        key = ''
    if not key:
        raise RuntimeError('Set OPENROUTER_API_KEY or add the openrouter-maturaarbeit keychain entry')
    return key


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def get_json(url):
    with urlopen(Request(url, headers={'User-Agent': 'maturaarbeit-distillation/1'}), timeout=30) as r:
        return json.load(r)


def remaining_credits(api_key):
    req = Request(CREDITS, headers={'Authorization': 'Bearer ' + api_key,
                                    'User-Agent': 'maturaarbeit-distillation/1'})
    with urlopen(req, timeout=30) as r:
        data = json.load(r)['data']
    return float(data['total_credits']) - float(data['total_usage'])


def endpoint():
    rows = get_json(ENDPOINTS)['data']['endpoints']
    matches = [e for e in rows if e.get('tag') == PROVIDER]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one {PROVIDER} endpoint; got {len(matches)}')
    e = matches[0]
    if e.get('quantization') != 'fp8' or e.get('status') != 0:
        raise RuntimeError('Pinned FP8 endpoint is unavailable')
    params = set(e.get('supported_parameters', []))
    if not {'reasoning', 'include_reasoning', 'temperature', 'top_p', 'max_tokens'} <= params:
        raise RuntimeError('Pinned endpoint lacks required generation controls')
    return {'name': e['name'], 'tag': e['tag'], 'quantization': e['quantization'],
            'prompt_usd_per_token': float(e['pricing']['prompt']),
            'completion_usd_per_token': float(e['pricing']['completion']),
            'checked_at': now()}


def request(payload, api_key, timeout):
    body = json.dumps(payload).encode()
    req = Request(CHAT, body, headers={'Authorization': 'Bearer ' + api_key,
                  'Content-Type': 'application/json', 'Accept': 'text/event-stream'}, method='POST')
    try:
        with urlopen(req, timeout=timeout) as resp:
            content, reasoning = [], []
            usage = None
            finish_reason = None
            request_id = resp.headers.get('X-Request-Id')
            for raw in resp:
                line = raw.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                chunk = json.loads(data)
                if chunk.get('error'):
                    err = chunk['error']
                    code = err.get('code') if isinstance(err, dict) else None
                    if code in (408, 409, 425, 429) or isinstance(code, int) and code >= 500:
                        raise TransientError(f'OpenRouter stream error: {err}')
                    raise RuntimeError(f'OpenRouter stream error: {err}')
                if chunk.get('id'):
                    request_id = chunk['id']
                if chunk.get('usage'):
                    usage = chunk['usage']
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('content'):
                        content.append(delta['content'])
                    for field in ('reasoning', 'reasoning_content', 'reasoning_details'):
                        if delta.get(field):
                            reasoning.append(str(delta[field]))
                    if choice.get('finish_reason'):
                        finish_reason = choice['finish_reason']
            return {'text': ''.join(content), 'reasoning_leak': bool(reasoning),
                    'usage': usage, 'finish_reason': finish_reason, 'request_id': request_id}
    except HTTPError as e:
        detail = e.read(500).decode('utf-8', 'replace')
        if e.code in (408, 409, 425, 429) or e.code >= 500:
            raise TransientError(f'HTTP {e.code}: {detail}') from e
        raise RuntimeError(f'HTTP {e.code}: {detail}') from e
    except (URLError, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected) as e:
        raise TransientError(str(e)) from e


class TransientError(Exception):
    pass


def generate(candidate, args, api_key):
    payload = {'model': MODEL, 'messages': [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': 'Continue this text:\n\n' + candidate['prefix']}],
        'stream': True, 'stream_options': {'include_usage': True},
        'provider': {'only': [PROVIDER], 'allow_fallbacks': False},
        'reasoning': {'enabled': False}, 'include_reasoning': False,
        'temperature': args.temperature, 'top_p': args.top_p,
        'max_tokens': args.max_tokens}
    for attempt in range(1, args.max_retries + 1):
        try:
            result = request(payload, api_key, args.timeout)
            result['attempts'] = attempt
            return result
        except TransientError:
            if attempt == args.max_retries:
                raise
            time.sleep(min(60, 2 ** min(attempt, 5)) * random.uniform(.8, 1.2))


def candidates(source, tok, prefix_tokens, max_target_tokens):
    """Yield nonoverlapping source windows with a shared human continuation."""
    with source.open(encoding='utf-8') as f:
        for document_no, line in enumerate(f):
            row = json.loads(line)
            raw = row['text']
            key = document_key(raw)
            if key != row['document_sha256'] or split_for(key) != 'finetune':
                raise ValueError(f'Invalid fine-tune document at line {document_no + 1}')
            enc = tok.encode(raw)
            ids, offsets = enc.ids, enc.offsets
            step = prefix_tokens + max_target_tokens
            for start in range(0, len(ids) - prefix_tokens - 31, step):
                end = min(start + step, len(ids))
                if end - start < prefix_tokens + 32:
                    continue
                p_end = offsets[start + prefix_tokens - 1][1]
                t_end = offsets[end - 1][1]
                prefix = raw[offsets[start][0]:p_end]
                human = raw[p_end:t_end]
                if prefix.strip() and human.strip():
                    yield {'id': f'{document_no}:{start}', 'document_sha256': key,
                           'prefix': prefix, 'human': human}


def rejection(text, token_ids, args):
    if not text.strip():
        return 'empty'
    if len(token_ids) < args.min_tokens:
        return 'short'
    if len(token_ids) > args.max_target_tokens:
        return 'long_student_target'
    n = args.ngram_size
    grams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids)-n+1)]
    if grams and 1 - len(set(grams)) / len(grams) > args.max_repeated_ngram_fraction:
        return 'repetitive'
    if '<think>' in text.lower() or '</think>' in text.lower():
        return 'reasoning_marker'
    return None


def connect(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS results ('
               'id TEXT PRIMARY KEY, document_sha256 TEXT, prefix TEXT, human TEXT, teacher TEXT, '
               'student_tokens INTEGER, input_tokens INTEGER, output_tokens INTEGER, '
               'reasoning_tokens INTEGER, billed_usd REAL, rejection TEXT, finish_reason TEXT, '
               'request_id TEXT, attempts INTEGER, created_at TEXT, teacher_raw TEXT)')
    if 'teacher_raw' not in {row[1] for row in db.execute('PRAGMA table_info(results)')}:
        db.execute('ALTER TABLE results ADD COLUMN teacher_raw TEXT')
    return db


def totals(db):
    row = db.execute('SELECT COUNT(*), COALESCE(SUM(CASE WHEN rejection IS NULL THEN student_tokens ELSE 0 END),0), '
                     'COALESCE(SUM(billed_usd),0), COALESCE(SUM(input_tokens),0), '
                     'COALESCE(SUM(output_tokens),0), '
                     'COALESCE(SUM(CASE WHEN rejection IS NOT NULL THEN 1 ELSE 0 END),0) FROM results').fetchone()
    return dict(zip(('requests', 'accepted_student_tokens', 'estimated_usd',
                     'input_tokens', 'output_tokens', 'rejected'), row))


def paired_texts(tok, teacher, human, cap):
    teacher_ids = tok.encode(teacher).ids
    human_ids = tok.encode(human).ids
    count = min(len(teacher_ids), len(human_ids), cap)
    # Byte-level BPE may change a boundary token when a sequence is decoded
    # alone. Back off until both decoded continuations re-encode identically.
    while count:
        t = tok.decode(teacher_ids[:count])
        h = tok.decode(human_ids[:count])
        if len(tok.encode(t).ids) == count and len(tok.encode(h).ids) == count:
            return t, h, count
        count -= 1
    return '', '', 0


def record(db, candidate, response, tok, prices, args):
    usage = response['usage']
    if not usage:
        raise RuntimeError('Missing final stream usage; cannot account for spend safely')
    inputs = usage.get('prompt_tokens')
    outputs = usage.get('completion_tokens')
    if not isinstance(inputs, int) or not isinstance(outputs, int):
        raise RuntimeError('Missing prompt/completion token usage')
    details = usage.get('completion_tokens_details') or usage.get('completionTokensDetails') or {}
    reasoning = details.get('reasoning_tokens', details.get('reasoningTokens',
                            usage.get('reasoning_tokens', 0))) or 0
    if not isinstance(reasoning, int):
        raise RuntimeError('Unparseable reasoning-token count')
    raw_text = response['text']
    text, human, count = paired_texts(tok, raw_text, candidate['human'], args.max_target_tokens)
    ids = tok.encode(text).ids
    reason = rejection(text, ids, args)
    if response['reasoning_leak'] or reasoning:
        reason = 'reasoning_present'
    if response['finish_reason'] not in ('stop', 'length'):
        reason = 'incomplete'
    billed = inputs * prices['prompt_usd_per_token'] + outputs * prices['completion_usd_per_token']
    db.execute('INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
               (candidate['id'], candidate['document_sha256'], candidate['prefix'],
                human, text,
                count, inputs, outputs, reasoning, billed, reason,
                response['finish_reason'], response['request_id'], response['attempts'], now(), raw_text))
    db.commit()
    if reasoning or response['reasoning_leak']:
        raise RuntimeError('Reasoning was generated despite disabling it; run stopped')


def export(db, out):
    for name, column in [('teacher', 'teacher'), ('control', 'human')]:
        path = out / f'{name}.jsonl'
        tmp = path.with_suffix('.jsonl.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for row in db.execute(f'SELECT id, document_sha256, prefix, {column}, student_tokens '
                                  'FROM results WHERE rejection IS NULL ORDER BY rowid'):
                f.write(json.dumps(dict(zip(('id', 'document_sha256', 'prefix',
                                             'continuation', 'student_target_tokens'), row)),
                                   ensure_ascii=False) + '\n')
        tmp.replace(path)
    return {name: sha256(out / f'{name}.jsonl') for name in ('teacher', 'control')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=Path('data/raw'))
    p.add_argument('--tokenizer', type=Path, default=Path('data/tokenizer.json'))
    p.add_argument('--out', type=Path, default=Path('runs/distillation'))
    p.add_argument('--target-tokens', type=int, default=50_000_000)
    p.add_argument('--max-usd', type=float, default=9.50)
    p.add_argument('--max-requests', type=int, default=0, help='Pilot bound; 0 means no request-count limit')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--prefix-tokens', type=int, default=256)
    p.add_argument('--max-target-tokens', type=int, default=512)
    p.add_argument('--max-tokens', type=int, default=512, help='Teacher tokenizer output cap')
    p.add_argument('--min-tokens', type=int, default=32)
    p.add_argument('--ngram-size', type=int, default=4)
    p.add_argument('--max-repeated-ngram-fraction', type=float, default=.5)
    p.add_argument('--temperature', type=float, default=.3)
    p.add_argument('--top-p', type=float, default=.9)
    p.add_argument('--max-retries', type=int, default=8)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--status-seconds', type=int, default=30)
    p.add_argument('--export', action='store_true', help='Export already generated accepted pairs without API calls')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    db = connect(a.out / 'responses.sqlite3')
    if a.export:
        print(export(db, a.out), flush=True)
        return
    if min(a.target_tokens, a.max_usd, a.workers, a.prefix_tokens, a.max_target_tokens,
           a.max_tokens, a.min_tokens, a.max_retries, a.timeout) <= 0:
        p.error('Targets, limits and worker/retry/time values must be positive')
    if a.prefix_tokens + a.max_target_tokens > 1024 or a.min_tokens > a.max_target_tokens:
        p.error('Student context exceeds 1024 or minimum target exceeds maximum')
    if not 0 <= a.temperature <= 2 or not 0 < a.top_p <= 1 or not 0 <= a.max_repeated_ngram_fraction <= 1:
        p.error('Invalid generation or filtering value')
    source = a.raw / 'finetune.jsonl'
    manifest = json.loads((a.raw / 'manifest.json').read_text())
    if manifest['files']['finetune'] != sha256(source):
        raise RuntimeError('Fine-tune source checksum differs from manifest')
    tok_meta = json.loads(a.tokenizer.with_suffix('.manifest.json').read_text())
    if tok_meta['tokenizer_sha256'] != sha256(a.tokenizer):
        raise RuntimeError('Tokenizer checksum differs from manifest')
    if tok_meta['raw_manifest_sha256'] != sha256(a.raw / 'manifest.json'):
        raise RuntimeError('Tokenizer belongs to another raw dataset')
    tok = Tokenizer.from_file(str(a.tokenizer))
    # Operational caps may change between pilot and resumed production runs.
    settings = {k: v for k, v in vars(a).items()
                if k not in ('out', 'export', 'max_usd', 'max_requests', 'workers',
                             'max_retries', 'timeout', 'status_seconds')}
    settings.update(source_sha256=sha256(source), tokenizer_sha256=sha256(a.tokenizer),
                    model=MODEL, provider=PROVIDER, system_prompt=SYSTEM)
    settings = json.loads(json.dumps(settings, default=str))
    settings_path = a.out / 'settings.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise RuntimeError('Existing run has different settings; choose a new --out')
    else:
        if totals(db)['requests']:
            raise RuntimeError('Responses exist without settings')
        atomic_json(settings_path, settings)
    prices = endpoint()
    old_price = a.out / 'endpoint.json'
    if old_price.exists():
        old = json.loads(old_price.read_text())
        if (prices['prompt_usd_per_token'] > old['prompt_usd_per_token'] or
                prices['completion_usd_per_token'] > old['completion_usd_per_token']):
            raise RuntimeError('Endpoint price increased; review before resuming')
    atomic_json(old_price, prices)
    key = api_key()
    seen = {row[0] for row in db.execute('SELECT id FROM results')}
    iterator = (c for c in candidates(source, tok, a.prefix_tokens, a.max_target_tokens)
                if c['id'] not in seen)
    state = totals(db)
    pending = {}
    last_status = 0
    last_price_check = time.monotonic()
    last_credit_check = 0
    account_remaining = None
    exhausted = False
    error = None
    pool = ThreadPoolExecutor(max_workers=a.workers)
    try:
        while True:
            if time.monotonic() - last_credit_check >= 10:
                account_remaining = remaining_credits(key)
                last_credit_check = time.monotonic()
            if time.monotonic() - last_price_check >= 600:
                current = endpoint()
                if (current['prompt_usd_per_token'] > prices['prompt_usd_per_token'] or
                        current['completion_usd_per_token'] > prices['completion_usd_per_token']):
                    error = 'Pinned endpoint price increased during the run'
                    atomic_json(a.out / 'error.json', {'at': now(), 'error': error})
                    break
                last_price_check = time.monotonic()
            # Reserve a full worst-case response for each in-flight request.
            reserve = (a.workers * (a.max_tokens * prices['completion_usd_per_token'] +
                       (a.prefix_tokens + 200) * prices['prompt_usd_per_token']))
            while (not exhausted and len(pending) < a.workers and
                   state['accepted_student_tokens'] < a.target_tokens and
                   state['estimated_usd'] + reserve < a.max_usd and
                   account_remaining is not None and account_remaining > reserve + .01 and
                   (not a.max_requests or state['requests'] + len(pending) < a.max_requests)):
                try:
                    c = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                pending[pool.submit(generate, c, a, key)] = c
            if not pending:
                break
            done, _ = wait(pending, timeout=a.status_seconds, return_when=FIRST_COMPLETED)
            for future in done:
                c = pending.pop(future)
                try:
                    record(db, c, future.result(), tok, prices, a)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    atomic_json(a.out / 'error.json', {'at': now(), 'candidate_id': c['id'], 'error': error})
                    break
                row = db.execute('SELECT student_tokens, input_tokens, output_tokens, billed_usd, rejection '
                                 'FROM results WHERE id=?', (c['id'],)).fetchone()
                student, inputs, outputs, billed, reason = row
                state['requests'] += 1
                state['input_tokens'] += inputs
                state['output_tokens'] += outputs
                state['estimated_usd'] += billed
                if reason:
                    state['rejected'] += 1
                else:
                    state['accepted_student_tokens'] += student
            if error:
                break
            if time.monotonic() - last_status >= a.status_seconds:
                atomic_json(a.out / 'status.json', dict(state, pending=len(pending), updated_at=now(),
                                                       target_tokens=a.target_tokens, max_usd=a.max_usd,
                                                       account_remaining_usd=account_remaining))
                print(json.dumps(state), flush=True)
                last_status = time.monotonic()
    finally:
        if error:
            pool.shutdown(wait=False, cancel_futures=True)
        else:
            pool.shutdown(wait=True)
    atomic_json(a.out / 'status.json', dict(state, pending=0, updated_at=now(),
                                           target_tokens=a.target_tokens, max_usd=a.max_usd,
                                           account_remaining_usd=account_remaining))
    if error:
        raise RuntimeError(error)
    if state['accepted_student_tokens'] >= a.target_tokens:
        hashes = export(db, a.out)
        atomic_json(a.out / 'complete.json', dict(state, files=hashes, completed_at=now()))
        print('Complete:', state, hashes, flush=True)
    else:
        print('Stopped before target (budget, pilot limit, or source exhaustion):', state, file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
