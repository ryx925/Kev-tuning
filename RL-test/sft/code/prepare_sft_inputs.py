"""Validate and freeze SFT data, prompts and settings without loading model weights."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parents[1] / 'models/Qwen3-1.7B-modelscope'
sys.path.insert(0, str(ROOT / 'src'))
from sft_plan import DEFAULTS, add_training_options, plan_steps
from trip_chain.data.sft_input import (
    LEGACY_PROMPT, LEGACY_USER_PROMPT, assert_disjoint, encode_sample, read_annotations, user_template,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_limits(lengths):
    # Use only training examples for both limits. The answer includes EOS.
    def padded(longest, minimum):
        return max(minimum, math.ceil(longest / 256) * 256)

    return {
        'max_length': padded(max(total for total, _ in lengths), 2048),
        'max_new_tokens': padded(max(answer for _, answer in lengths), 1024),
    }


def measure(rows, tok, system, user_prompt):
    lengths = []
    for row in rows:
        pi, ai = encode_sample(tok, system, row, user_prompt)
        lengths.append((len(pi) + len(ai), len(ai)))
    return lengths


def summarize(lengths):
    ordered = sorted(total for total, _ in lengths)
    return {
        'min_tokens': ordered[0], 'median_tokens': ordered[len(ordered)//2], 'max_tokens': ordered[-1],
        'max_target_tokens': max(answer for _, answer in lengths),
        'over_old_2048': sum(n > 2048 for n in ordered),
        'total_tokens': sum(ordered), 'target_tokens': sum(answer for _, answer in lengths),
    }


def prepare(args, tok):
    run = args.run_dir.resolve()
    if run.exists():
        raise ValueError('Use a new run directory to preserve earlier experiments')
    paths = {'train': args.train_file.resolve(), 'test': args.test_file.resolve()}
    directory = paths['train'].parent
    index = directory / 'index.csv'
    prompt = directory / 'system_prompt.txt'
    indexed = index.is_file()
    policy = getattr(args, 'edge_policy', 'journey')
    profile = getattr(args, 'loss_profile', 'uniform')
    if policy == 'adjacent' and not indexed:
        raise ValueError('The adjacent experiment needs indexed train/validation/test splits')
    if profile not in ('uniform', 'content') or (profile == 'content' and policy != 'adjacent'):
        raise ValueError('Unknown loss profile or unsupported edge policy for field weighting')
    validation = getattr(args, 'validation_file', None)
    if indexed:
        paths['validation'] = (validation or directory / 'validation.jsonl').resolve()
        if any(p.parent != directory for p in paths.values()):
            raise ValueError('All three splits must come from the same indexed dataset')
    elif validation or prompt.exists() or (paths['test'].parent / 'index.csv').exists():
        raise ValueError('Full SFT requires index.csv and system_prompt.txt beside the three splits')

    # Check labels as well as text: different releases can share all IDs and passages.
    manifest_path = directory / 'manifest.json'
    manifest = {}
    if indexed and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        inputs = [(f'{s}.jsonl', p) for s, p in paths.items()] + [('index.csv', index)]
        if policy == 'journey' or 'system_prompt.txt' in manifest['sha256']:
            inputs.append(('system_prompt.txt', prompt))
        for name, path in inputs:
            if sha256(path) != manifest['sha256'][name]:
                raise ValueError(f'{name} differs from the dataset manifest')

    if policy == 'adjacent':
        from trip_chain.data.adjacent import SYSTEM_PROMPT, USER_PROMPT
        # Only take the release prompt for a verified adjacent dataset.
        # Older fixtures can contain a conflicting journey prompt.
        published = str(manifest.get('version', '')).startswith(
            ('activity_chains_adjacent_', 'activity_chains_refined_'))
        if published and 'system_prompt.txt' not in manifest['sha256']:
            raise ValueError('Missing adjacent system prompt hash in manifest')
        system_bytes = prompt.read_bytes() if published else SYSTEM_PROMPT.encode('utf-8')
        if published and hashlib.sha256(system_bytes).hexdigest() != manifest['sha256']['system_prompt.txt']:
            raise ValueError('Adjacent system prompt changed during preparation')
        user_bytes = USER_PROMPT.encode('utf-8')
    else:
        system_bytes = prompt.read_bytes() if indexed else LEGACY_PROMPT.encode('utf-8')
        user_bytes = ((ROOT.parent / 'user_prompt.txt').read_bytes() if indexed
                      else LEGACY_USER_PROMPT.encode('utf-8'))
    system = system_bytes.decode('utf-8-sig')
    user_prompt = user_template(user_bytes)
    if not system.strip():
        raise ValueError('Empty system prompt')
    splits = {name: read_annotations(path, require_local_edges=indexed, allowed_splits={name},
                                     edge_policy=policy)
              for name, path in paths.items()}
    for a, b in combinations(splits.values(), 2):
        assert_disjoint(a, b)
    if indexed and manifest_path.is_file():
        for name, rows in splits.items():
            if len(rows) != manifest[name]:
                raise ValueError(f'Incorrect {name} record count')

    lengths = measure(splits['train'], tok, system, user_prompt)
    limits = token_limits(lengths)
    parameters = {key: getattr(args, key, value) for key, value in DEFAULTS.items()}
    plan = plan_steps(len(splits['train']), parameters)
    audit = {
        **summarize(lengths), **limits, **plan,
        'normalized_text_overlap': 0, 'duplicate_ids_or_texts': 0, 'target_shapes_valid': True,
        'normalization': 'IDs and sources resolved in memory only; target contains chains only',
    }
    if policy == 'adjacent':
        audit.update(edge_policy=policy, loss_profile=profile,
                     prompt_source=('dataset/system_prompt.txt + trip_chain.data.adjacent.USER_PROMPT'
                                    if published else 'trip_chain.data.adjacent'))
        for name, rows in splits.items():
            edges = [e for r in rows for c in r['chains'] for e in c['edges']]
            audit[name + '_transitions'] = len(edges)
            audit[name + '_both_null'] = sum(
                e['travel_mode'] is None and e['travel_duration'] is None for e in edges)
        if profile == 'content':
            from trip_chain.training.field_loss import answer_weights
            for r in splits['train']:
                _, ids = encode_sample(tok, system, r, user_prompt)
                answer_weights(tok, r['chains'], ids, profile)
    dataset = run / 'dataset'
    dataset.mkdir(parents=True)
    (run / 'system_prompt.txt').write_bytes(system_bytes)
    (run / 'user_prompt.txt').write_bytes(user_bytes)
    cfg = {
        'model': str(args.model), 'expected_samples': len(splits['train']),
        'system_prompt_sha256': sha256(run / 'system_prompt.txt'),
        'user_prompt_sha256': sha256(run / 'user_prompt.txt'),
        'require_local_edges': indexed, 'allow_synthetic': True, **parameters, **limits,
        'selection_metric': 'validation.overall.micro_f1' if indexed else 'last_epoch',
    }
    if policy == 'adjacent':
        cfg.update(edge_policy=policy, loss_profile=profile)
    if indexed:
        shutil.copy2(index, dataset / 'index.csv')
        cfg['index_sha256'] = sha256(dataset / 'index.csv')
        if manifest_path.is_file():
            shutil.copy2(manifest_path, dataset / 'manifest.json')

    for name, rows in splits.items():
        frozen = dataset / ('all_annotations.jsonl' if name == 'train' else f'{name}_annotations.jsonl')
        shutil.copy2(paths[name], frozen)
        cfg[f'{name}_file'] = str(frozen)
        cfg[f'source_{name}'] = str(paths[name])
        cfg[f'{name}_records'] = len(rows)
        cfg[f'{name}_sha256'] = sha256(frozen)
        audit[f'{name}_records'] = len(rows)
        audit[f'{name}_sha256'] = cfg[f'{name}_sha256']
        audit[f'{name}_sources'] = dict(Counter(r.get('source', 'unknown') for r in rows))
        audit[f'{name}_empty'] = sum(not r['chains'] for r in rows)
    cfg['dataset_sha256'] = cfg['train_sha256']
    audit.update(real_train=audit['train_sources'].get('real', 0),
                 synthetic_train=audit['train_sources'].get('generated', 0),
                 system_prompt_sha256=cfg['system_prompt_sha256'],
                 user_prompt_sha256=cfg['user_prompt_sha256'])
    for name, data in [('config', cfg), ('input_audit', audit)]:
        (run / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    snapshot = run / 'source_snapshot'
    snapshot.mkdir()
    for src in [Path(__file__), ROOT / 'train_sft_lora107.py', ROOT / 'evaluate_sft_epoch_checkpoint.py',
                ROOT / 'sft_plan.py', ROOT.parent / 'run_experiment.py']:
        shutil.copy2(src, snapshot / src.name)
    shutil.copytree(ROOT / 'src', snapshot / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-file', required=True, type=Path)
    p.add_argument('--validation-file', type=Path)
    p.add_argument('--test-file', required=True, type=Path)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    add_training_options(p)
    args = p.parse_args()
    args.model = args.model.resolve()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    print(json.dumps(prepare(args, tok), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
