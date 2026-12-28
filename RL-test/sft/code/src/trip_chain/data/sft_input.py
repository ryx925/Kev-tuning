"""SFT input validation and shared Qwen prompt/target formatting."""
import csv
import hashlib
import json
from pathlib import Path
from trip_chain.data.grpo import SYSTEM_PROMPT, strict_json, target_without_evidence, validate_shape

LEGACY_PROMPT = SYSTEM_PROMPT.replace(
    'Connect every consecutive pair of nodes.',
    'Connect activities with travel edges when travel is supported by the passage; '
    'consecutive activities at the same place need not have a travel edge.',
)
LEGACY_USER_PROMPT = 'Extract chains from this passage:\n\n{passage}'

def frozen_prompt(run, config):
    path = Path(run) / 'system_prompt.txt'
    expected = config.get('system_prompt_sha256')
    if not expected:  # Older Windows runs wrote CRLF but used LF in the chat template.
        if not path.exists():
            path.write_bytes(LEGACY_PROMPT.encode('utf-8'))
        return path.read_text(encoding='utf-8-sig')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Frozen system prompt differs from the prepared run')
    return raw.decode('utf-8-sig')

def user_template(raw):
    template = raw.decode('utf-8-sig').rstrip('\r\n')
    if template.count('{passage}') != 1:
        raise ValueError('User prompt must contain exactly one {passage} placeholder')
    return template

def frozen_user_prompt(run, config):
    expected = config.get('user_prompt_sha256')
    if not expected:
        return LEGACY_USER_PROMPT
    raw = (Path(run) / 'user_prompt.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Frozen user prompt differs from the prepared run')
    return user_template(raw)

def prompt_ids(tok, system, text, user_prompt):
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': user_prompt.replace('{passage}', text)}]
    prompt = tok.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return tok.encode(prompt, add_special_tokens=False)

def encode_sample(tok, system, row, user_prompt):
    target = target_without_evidence(row['chains'])
    answer = json.dumps(target, ensure_ascii=False, separators=(',', ':')) + tok.eos_token
    return prompt_ids(tok, system, row['text'], user_prompt), tok.encode(answer, add_special_tokens=False)

def text_key(text):
    return hashlib.sha256(' '.join(text.split()).casefold().encode('utf-8')).hexdigest()

def read_source_index(path):
    index = {}
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for item in csv.DictReader(handle):
            key = item['id']
            if key in index or item['source'] not in ('real', 'generated'):
                raise ValueError(f'{key}: duplicate ID or invalid source in {path}')
            index[key] = item
    return index

def validate_annotation(target, *, require_local_edges=True):
    """Check full SFT answers and gold alike. Legacy gold permits boundary edges."""
    validate_shape(target)
    for chain in target['chains']:
        nodes = chain['nodes']
        if require_local_edges:
            # validate_shape checks string contents but allows nulls and evidence for legacy data.
            if chain['person']['person_name'] is None:
                raise ValueError('Each person needs a name, pronoun or role description')
            if not nodes or any(node['activity_name'] is None for node in nodes):
                raise ValueError('Each person needs activities with nonempty names')
            if any('evidence' in item for item in nodes + chain['edges']):
                raise ValueError('Unexpected evidence field in SFT answer')
        if any(node['sequence'] != i for i, node in enumerate(nodes, 1)):
            raise ValueError('non-consecutive node sequences')
        seen = set()
        for edge in chain['edges']:
            a, b = edge['from_sequence'], edge['to_sequence']
            if (a, b) in seen:
                raise ValueError('duplicate edge')
            seen.add((a, b))
            if require_local_edges:
                if a is None or b is None or not 1 <= a < b <= len(nodes):
                    raise ValueError('Travel requires two existing activity endpoints in forward order')
            elif (a is None and b is None) or any(v is not None and v > len(nodes) for v in (a, b)):
                raise ValueError('missing edge endpoint')

def read_annotations(path, *, require_local_edges=False, allowed_splits=None, allow_synthetic=True,
                     edge_policy='journey'):
    if edge_policy not in ('journey', 'adjacent'):
        raise ValueError(f'Unknown edge policy {edge_policy}')
    if edge_policy == 'adjacent':
        from trip_chain.data.adjacent import validate_adjacent_gold
        require_local_edges = True
    path = Path(path)
    index_path = path.with_name('index.csv')
    index = read_source_index(index_path) if index_path.is_file() else None
    rows, ids, texts = [], set(), set()
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        r = strict_json(line)
        if not isinstance(r, dict):
            raise ValueError(f'Line {number}: expected an annotation object')
        key = r.get('chunk_id', r.get('id'))
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f'Line {number}: missing string id/chunk_id')
        if r.get('id') and r.get('chunk_id') and r['id'] != r['chunk_id']:
            raise ValueError(f'Line {number}: conflicting id and chunk_id')
        if not isinstance(r.get('text'), str) or not r['text'].strip():
            raise ValueError(f'{key}: missing text')
        if require_local_edges and set(r) - {'id', 'chunk_id', 'text', 'chains'}:
            raise ValueError(f'{key}: unexpected annotation fields')
        digest = text_key(r['text'])
        if key in ids or digest in texts:
            raise ValueError(f'{key}: duplicate id or normalized text')
        if index is not None:
            meta = index.get(key)
            if meta is None or meta['text_sha256'] != digest:
                raise ValueError(f'{key}: missing ID or text mismatch in {index_path}')
            if allowed_splits is not None and meta['split'] not in allowed_splits:
                raise ValueError(f"{key}: unexpected split {meta['split']}")
            r['source'] = meta['source']
            r['split'] = meta['split']
            r['split_group'] = meta.get('split_group')
        elif isinstance(r.get('synthetic'), bool):
            r['source'] = 'generated' if r['synthetic'] else 'real'
        if not allow_synthetic and r.get('source') == 'generated':
            raise ValueError(f'{key}: synthetic training data requires allow_synthetic=true')
        # Inspect the raw chains before projection could hide unexpected fields.
        # Historical test annotations intentionally carry additional review metadata.
        target = {'chains': r.get('chains')} if require_local_edges else target_without_evidence(r['chains'])
        try:
            if edge_policy == 'adjacent':
                validate_adjacent_gold(target)
            else:
                validate_annotation(target, require_local_edges=require_local_edges)
        except ValueError as exc:
            raise ValueError(f'{key}: {exc}') from exc
        ids.add(key); texts.add(digest)
        rows.append({**r, 'chunk_id': key})
    if not rows:
        raise ValueError('Empty annotation file')
    return rows

def assert_disjoint(train, test):
    for field, key in [('ID', lambda r: r['chunk_id']), ('text', lambda r: text_key(r['text'])),
                       ('split_group', lambda r: r.get('split_group'))]:
        seen = {key(r) for r in train} - {None, ''}
        for row in test:
            if key(row) in seen:
                raise ValueError(f"Cross-split {field} overlap: {row['chunk_id']}")
