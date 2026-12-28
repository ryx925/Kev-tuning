"""Optional value-aware SFT token weights for compact, answer-only chain JSON."""
import json

from trip_chain.data.grpo import PERSON_FIELDS, target_without_evidence

PROFILES = ('uniform', 'content')
CONTENT_FIELDS = frozenset((*PERSON_FIELDS, 'activity_name', 'activity_place',
                            'activity_start_time', 'activity_duration', 'travel_mode', 'travel_duration'))


def _content_mask(payload):
    """Scan scalar object members. Arrays in the target schema contain objects only."""
    mask = bytearray(len(payload))
    decode = json.JSONDecoder().raw_decode
    cursor = 0
    while cursor < len(payload):
        if payload[cursor] in '{}[],':
            cursor += 1
            continue
        key, end = decode(payload, cursor)
        if not isinstance(key, str) or payload[end:end + 1] != ':':
            raise ValueError('Expected a JSON field in the serialized SFT target')
        cursor = end + 1
        if payload[cursor] in '[{':
            continue
        value, end = decode(payload, cursor)
        if key in CONTENT_FIELDS and isinstance(value, str) and value:
            # Keep both enclosing quotes at 1. Escapes inside the value are content.
            mask[cursor + 1:end - 1] = b'\x01' * (end - cursor - 2)
        cursor = end
    return mask


def answer_weights(tok, chains, answer_ids, profile):
    """Return unshifted answer weights including EOS. Fail on any tokenization drift."""
    if profile not in PROFILES:
        raise ValueError(f'Unknown SFT weight profile: {profile}')
    payload = json.dumps(target_without_evidence(chains), ensure_ascii=False, separators=(',', ':'))
    answer = payload + tok.eos_token
    if profile == 'uniform':
        if list(tok.encode(answer, add_special_tokens=False)) != list(answer_ids):
            raise ValueError('Answer token IDs differ from serialized SFT target')
        return [1.0] * len(answer_ids)

    encoded = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded['input_ids']) != list(answer_ids):
        raise ValueError('Answer token IDs differ from serialized SFT target')
    offsets = encoded.get('offset_mapping')
    if not offsets or len(offsets) != len(answer_ids):
        raise ValueError('Content weighting requires one character span per answer token')
    mask = _content_mask(payload)
    weights = []
    covered = 0
    for start, end in offsets:
        # Some UTF-8 code points occupy several tokens with overlapping spans.
        if not (0 <= start <= covered and start < end <= len(answer)):
            raise ValueError('Incomplete or invalid answer token offsets')
        covered = max(covered, end)
        if start >= len(payload):
            weights.append(1.0)
        elif end > len(payload):
            raise ValueError('A token crosses the JSON/EOS boundary')
        else:
            # A token may straddle a delimiter and a value. Only the value's
            # character fraction contributes to the difference from unit weight.
            fraction = sum(mask[start:end]) / (end - start)
            weights.append(1.0 + 0.2 * fraction)
    if covered != len(answer):
        raise ValueError('Incomplete answer token offsets')
    return weights


def weighted_ce(logits, target, weights):
    """Sum weighted CE for one chunk. Normalize once over all supervised tokens."""
    import torch.nn.functional as F

    if logits.shape[:-1] != target.shape or weights.shape != target.shape:
        raise ValueError('Mismatched logits, target or weight dimensions')
    labels = target.reshape(-1)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels,
                           ignore_index=-100, reduction='none')
    return (loss * weights.reshape(-1).masked_fill(labels == -100, 0)).sum()
