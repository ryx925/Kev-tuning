"""Verify the public release or reconstruct the private working set offline."""
import argparse
from getpass import getpass
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def records(data, count):
    rows = {}
    for line in data.splitlines(keepends=True):
        row = json.loads(line)
        key = row['id']
        require(key not in rows and set(row) == {'id', 'text', 'chains'}, 'Invalid or repeated ID')
        require(isinstance(row['text'], str) and isinstance(row['chains'], list), key)
        for c in row['chains']:
            require(bool(c['person']['person_name'].strip()), key)
            nodes = c['nodes']
            require(nodes and all(n['sequence'] == j and n['activity_name'].strip()
                                  for j, n in enumerate(nodes, 1)), key)
            pairs = [(e['from_sequence'], e['to_sequence']) for e in c['edges']]
            require(pairs == [(i, i+1) for i in range(1, len(nodes))], key)
        rows[key] = line
    require(len(rows) == count, 'Wrong record count')
    return rows

def combine(rows):
    return b''.join(rows[i] for i in sorted(rows))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='New folder outside the checkout for private data')
    p.add_argument('--key-file', type=Path, help='Local password file. Without it, prompt securely.')
    args = p.parse_args()
    for row in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        sha, name = row.split('  ', 1)
        require(digest((ROOT/name).read_bytes()) == sha, 'Checksum mismatch: ' + name)
    hold = records((ROOT/'generalization/test.jsonl').read_bytes(), 200)
    supp = records((ROOT/'supplemental/public_515.jsonl').read_bytes(), 515)
    require(not hold.keys() & supp.keys(), 'Overlapping IDs')
    inputs = [json.loads(line) for line in (ROOT/'generalization/inputs.jsonl').read_bytes().splitlines()]
    require(inputs == [{'id': k, 'text': json.loads(line)['text']} for k,line in hold.items()],
            'Unlabeled inputs do not match the test set')
    print('Verified 200 held-out records, 515 public supplemental records and file checksums.')
    if not args.out:
        return
    try:
        import pyzipper
    except ImportError as exc:
        raise SystemExit('Install pyzipper to unlock the restricted records.') from exc
    target = args.out.expanduser().resolve()
    require(not target.exists(), 'Use a new output directory')
    require(not any((q/'.git').exists() for q in [target, *target.parents]),
            'Use a folder outside any Git checkout to protect research data')
    password = (args.key_file.read_bytes().strip() if args.key_file
                else getpass('Research archive password: ').encode('utf-8'))
    with pyzipper.AESZipFile(ROOT/'supplemental/restricted_335.zip') as archive:
        archive.setpassword(password)
        protected = records(archive.read('restricted_335.jsonl'), 335)
        sources = archive.read('sources_335.csv')
    require(not protected.keys() & (supp.keys() | hold.keys()), 'Overlapping IDs')
    full = combine({**hold, **supp, **protected})
    complement = combine({**supp, **protected})
    expected = json.loads((ROOT/'manifest.json').read_bytes())['reconstruction_sha256']
    require(digest(full) == expected['all_1050'] and digest(complement) == expected['supplemental_850'],
            'Reconstruction mismatch')
    target.mkdir(mode=0o700, parents=True)
    (target/'supplemental_850.jsonl').write_bytes(complement)
    (target/'sources_335.csv').write_bytes(sources)
    (target/'all_1050.jsonl').write_bytes(full)
    print('Recovered 850 supplemental rows. all_1050.jsonl includes the test set. Never train on it.')

if __name__ == '__main__':
    main()
