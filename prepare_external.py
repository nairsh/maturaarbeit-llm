"""Create a versioned WikiText-103 test corpus for external evaluation."""
import argparse
import json
from pathlib import Path

from common import document_key, rows, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', required=True)
    parser.add_argument('--fineweb-raw', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    source = Path(args.parquet)
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(output)
    raw = Path(args.fineweb_raw)
    fineweb = json.loads((raw / 'manifest.json').read_text())
    import sqlite3

    seen_path = output.with_suffix('.overlap-check.sqlite')
    if seen_path.exists():
        raise FileExistsError(seen_path)
    db = sqlite3.connect(seen_path)
    db.execute('CREATE TABLE seen (digest TEXT PRIMARY KEY)')
    for split in ('train', 'finetune', 'val', 'test'):
        path = raw / f'{split}.jsonl'
        if sha256(path) != fineweb['files'][split]:
            raise ValueError(f'FineWeb {split} checksum mismatch')
        db.executemany('INSERT OR IGNORE INTO seen VALUES (?)',
                       ((document_key(record['text']),) for record in rows(path)))
        db.commit()

    output.parent.mkdir(parents=True, exist_ok=True)
    documents = bytes_count = duplicates = 0
    with output.open('w', encoding='utf-8') as handle:
        for batch in pq.ParquetFile(source).iter_batches(columns=['text']):
            for text in batch.column('text').to_pylist():
                if not text or not text.strip():
                    continue
                if db.execute('SELECT 1 FROM seen WHERE digest = ?', (document_key(text),)).fetchone():
                    duplicates += 1
                    continue
                handle.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')
                documents += 1
                bytes_count += len(text.encode('utf-8'))
    if not documents:
        raise ValueError('No usable WikiText test documents')
    save_json(output.with_suffix('.manifest.json'), {
        'dataset': 'Salesforce/wikitext', 'config': 'wikitext-103-v1',
        'split': 'test', 'revision': 'b08601e04326c79dfdd32d625aee71d232d685c3',
        'source_parquet_sha256': sha256(source), 'text_sha256': sha256(output),
        'nonempty_documents': documents, 'utf8_bytes': bytes_count,
        'exact_overlaps_removed': duplicates,
        'format': 'JSON Lines, text field',
        'normalization': 'Empty or whitespace-only rows omitted; exact normalized overlaps with FineWeb removed; original text otherwise retained.',
        'fineweb_raw_manifest_sha256': sha256(raw / 'manifest.json'),
    })
    db.close()
    seen_path.unlink()
    print(f'WikiText test documents: {documents}; exact overlaps removed: {duplicates}')


if __name__ == '__main__':
    main()
