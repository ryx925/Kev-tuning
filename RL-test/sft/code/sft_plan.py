"""Shared SFT defaults, optimization schedule and validation-only model selection."""
import hashlib
import json
import math
from pathlib import Path

MODES = (('temperature_0.7', 0.7),)
LEGACY_MAX_NEW_TOKENS = 1024

LORA = {
    'r': 16, 'lora_alpha': 32, 'lora_dropout': .05, 'bias': 'none',
    'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
}
ADAMW = {'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': .01, 'foreach': False}
DEFAULTS = {
    'learning_rate': 2e-4, 'epochs': 3, 'gradient_accumulation_steps': 16, 'seed': 42,
    'warmup_ratio': .03, 'max_grad_norm': 1., 'loss_chunk_size': 128, 'scheduler': 'cosine',
    'quantization': False, 'lora': LORA, 'adamw': ADAMW,
}


def add_training_options(parser):
    for key in ('learning_rate', 'epochs', 'gradient_accumulation_steps', 'seed'):
        parser.add_argument('--' + key.replace('_', '-'), type=type(DEFAULTS[key]), default=DEFAULTS[key])
    parser.add_argument('--edge-policy', choices=('journey', 'adjacent'), default='journey',
                        help='Use adjacent for one explicit edge per consecutive activity pair')
    parser.add_argument('--loss-profile', choices=('uniform', 'content'), default='uniform',
                        help='Optional field weighting for the adjacent-activity experiment')


def plan_steps(samples, config):
    accum = config['gradient_accumulation_steps']
    epochs = config['epochs']
    lr = config['learning_rate']
    if min(accum, epochs, samples) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Samples, epochs, accumulation steps and learning rate must be positive')
    per_epoch = math.ceil(samples / accum)
    steps = per_epoch * epochs
    warmup = 0 if config['scheduler'] == 'constant' else min(steps - 1, math.ceil(steps * config['warmup_ratio']))
    return {'steps_per_epoch': per_epoch, 'total_steps': steps, 'warmup_steps': warmup,
            'last_batch_size': samples % accum or accum, 'sample_visits': samples * epochs}


def file_sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def adapter_fingerprints(checkpoint):
    return {'adapter_sha256': file_sha256(checkpoint / 'adapter_model.safetensors'),
            'adapter_config_sha256': file_sha256(checkpoint / 'adapter_config.json')}


def model_fingerprint(model):
    """Bind local weights, generation config, chat template and tokenizer to the scores."""
    files = {}
    for path in Path(model).iterdir():
        if path.is_file() and path.suffix in {'.json', '.safetensors', '.bin', '.model', '.jinja', '.txt'}:
            files[path.name] = file_sha256(path)
    if not any(name.endswith(('.safetensors', '.bin')) for name in files):
        raise ValueError(f'Missing local model weights in {model}')
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def evaluation_settings(config):
    """Use one source for generation, validation selection and the final test."""
    settings = {
        'model': config['model'], 'seed': config['seed'], 'modes': dict(MODES),
        'max_new_tokens': config.get('max_new_tokens', LEGACY_MAX_NEW_TOKENS),
        'top_p': 1.0, 'top_k': 0, 'repetition_penalty': 1.0, 'enable_thinking': False,
    }
    policy = config.get('edge_policy', 'journey')
    loss = config.get('loss_profile', 'uniform')
    if policy not in ('journey', 'adjacent') or loss not in ('uniform', 'content'):
        raise ValueError('Unknown SFT policy or loss profile')
    if policy == 'adjacent' and not config.get('validation_file'):
        raise ValueError('Adjacent activity evaluation needs indexed splits')
    if config.get('validation_file'):
        if config.get('require_local_edges') is not True or not config.get('max_new_tokens'):
            raise ValueError('Full SFT requires strict output checks and a generation limit')
        for key in ('dataset_sha256', 'index_sha256', 'system_prompt_sha256', 'user_prompt_sha256'):
            if not config.get(key):
                raise ValueError(f'Missing full SFT evaluation setting: {key}')
            settings[key] = config[key]
        settings.update(model_sha256=model_fingerprint(config['model']), scoring_version=2,
                        require_local_edges=True)
        if policy == 'adjacent':
            settings.update(scoring_version=3, edge_policy=policy, loss_profile=loss)
    else:
        for key in ('system_prompt_sha256', 'user_prompt_sha256', 'require_local_edges'):
            if config.get(key):
                settings[key] = config[key]
    return settings


def select_best_checkpoint(run, config):
    """Only publish a selection after every planned validation is complete."""
    if not config.get('validation_file'):
        raise ValueError('Checkpoint selection requires a validation split')
    validation = run / 'dataset/validation_annotations.jsonl'
    if file_sha256(validation) != config['validation_sha256']:
        raise ValueError('Frozen validation file differs from the prepared run')
    settings = evaluation_settings(config)
    scores = []
    for epoch in range(1, config['epochs'] + 1):
        folder = run / 'evaluations' / 'validation' / f'epoch-{epoch}'
        manifest = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        results = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        checkpoint = run / f'checkpoint-epoch-{epoch}'
        fingerprints = adapter_fingerprints(checkpoint)
        expected = dict(settings, epoch=epoch, split='validation', **fingerprints,
                        validation_sha256=config['validation_sha256'],
                        validation_records=config['validation_records'])
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f'Mismatched validation {key} at epoch {epoch}')
        if set(results) != set(settings['modes']):
            raise ValueError(f'Mismatched validation modes at epoch {epoch}')
        metrics = results[MODES[0][0]]
        if metrics['samples'] != config['validation_records']:
            raise ValueError(f'Mismatched validation sample count at epoch {epoch}')
        f1 = metrics['metrics']['overall']['f1']
        if type(f1) not in (int, float) or not 0 <= f1 <= 1:
            raise ValueError(f'Invalid validation F1 at epoch {epoch}')
        scores.append({'epoch': epoch, 'validation_micro_f1': f1, **fingerprints})
    # Python's max keeps the first epoch in the event of an exact tie.
    best = max(scores, key=lambda row: row['validation_micro_f1'])
    return {**best, 'checkpoint': f"checkpoint-epoch-{best['epoch']}",
            'metric': 'validation.overall.micro_f1', 'tie_break': 'earliest_epoch',
            'validation_sha256': config['validation_sha256'], 'scores': scores,
            'evaluation_settings': settings}
