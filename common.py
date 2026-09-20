"""Hilfsfunktionen zum Speichern und Wiedererkennen von Daten."""
import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def git_state():
    def run(*args):
        try:
            return subprocess.check_output(['git', *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return 'unavailable'
    return {'commit': run('rev-parse', 'HEAD'), 'working_tree': run('status', '--porcelain')}


def rows(path):
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def document_key(text):
    # Gleicher Text mit anderen Leerzeichen landet im selben Datenteil.
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()


def split_for(key):
    bucket = int(key[:16], 16) % 1000
    if bucket < 800:
        return 'train'
    if bucket < 980:
        return 'finetune'
    return 'val' if bucket < 990 else 'test'
