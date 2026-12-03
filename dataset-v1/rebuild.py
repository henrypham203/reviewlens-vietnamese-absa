"""Rebuild refined/ from original/ and changes.csv; validate the release checksums."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    def verify(path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest['sha256'][path.relative_to(root).as_posix()]:
            raise ValueError(f'Checksum mismatch: {path.name}')
    with (root / 'changes.csv').open(encoding='utf-8-sig', newline='') as f:
        changes = list(csv.DictReader(f))
    (root / 'refined').mkdir(exist_ok=True)
    for split in ('Train', 'Dev', 'Test'):
        source = root / 'original' / f'{split}.csv'
        dest = root / 'refined' / source.name
        verify(source)
        if split == 'Test':
            shutil.copyfile(source, dest)
        else:
            with source.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            for change in changes:
                if change['split'] != split:
                    continue
                row = rows[int(change['row0'])]
                assert row['comment'] == change['comment'] and row['index'] == change['source_index']
                aspect, old, new = [change[k] for k in ('aspect', 'old_label', 'new_label')]
                old_token, new_token = ['{' + aspect + '#' + x + '}' for x in (old, new)]
                if old == 'NONE':
                    assert '{' + aspect + '#' not in row['label']
                    row['label'] = row['label'].rstrip(';') + ';' + new_token + ';'
                else:
                    assert row['label'].count(old_token) == 1
                    row['label'] = row['label'].replace(old_token, '' if new == 'NONE' else new_token).replace(';;', ';').lstrip(';')
            with dest.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        verify(dest)
    print('Verified original files and reconstructed all three refined splits.')

if __name__ == '__main__':
    main()
