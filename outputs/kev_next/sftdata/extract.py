"""Incremental E5 training-only candidate extraction. Run with RL-test/.venv.

Each complete pred.jsonl row contributes official pairs first, then supplemental
pairs. Re-running after appends never changes an issued number. No labels are
assigned. ci, ni refer to the reference, pi, i to the prediction (zero based).
"""
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
from prepare import HERE, ROOT, digest, rows, train_rows

sys.path.insert(0, str(ROOT / "RL-test/sft/code/src"))
from trip_chain.evaluation import adjacent as a


def references():
    train, index = train_rows()
    inputs = HERE / "inputs.jsonl"
    meta = json.loads((HERE / "selection.json").read_bytes())
    if digest(inputs.read_bytes()) != meta["inputs_sha256"]:
        raise ValueError("The frozen input has changed")
    selected = list(rows(inputs))
    if [x["id"] for x in selected] != [x["id"] for x in meta["records"]]:
        raise ValueError("Selection order does not match inference inputs")
    refs = {}
    for x, m in zip(selected, meta["records"], strict=True):
        k = x["id"]
        if (k in refs or k not in train or index[k]["split"] != "train"
                or train[k]["text"] != x["text"]):
            raise ValueError(f"Unexpected training record {k}")
        refs[k] = (train[k]["chains"], m)
    return refs


STOP = set("a an the at as to for from in into of on off and with by or had has have "
           "her him his he she i it my our their they we was were be is are this that".split())


def words(value):
    return set(re.findall(r"[^\W_]+", a.norm(value or ""))) - STOP


def lexical(x, y):
    left, right = words(x), words(y)
    if not left or not right:
        return 0
    dice = 2 * len(left & right) / (len(left) + len(right))
    char = SequenceMatcher(None, a.norm(x), a.norm(y), autojunk=False).ratio()
    return max(dice, char if char >= 0.66 else 0)


def supplement(pred, gold, official):
    """One-to-one proposals among unused nodes of an officially aligned person."""
    used = {j for _, j in official.values()}
    pp = [i for i in range(len(pred)) if i not in official]
    gg = [j for j in range(len(gold)) if j not in used]
    if not pp or not gg:
        return []
    anchors = sorted((i, j) for i, (_, j) in official.items())

    def weight(i, j):
        p, g = pred[i], gold[j]
        if a.norm(p["activity_name"]) == a.norm(g["activity_name"]):
            return 0
        # Respect the existing anchors. Array order, not sequence values, matters.
        if any((i - x) * (j - y) < 0 for x, y in anchors):
            return 0
        before = [(x, y) for x, y in anchors if x < i]
        after = [(x, y) for x, y in anchors if x > i]
        lo, left = before[-1] if before else (-1, -1)
        hi, right = after[0] if after else (len(pred), len(gold))
        same_slot = hi - lo == right - left and i - lo == j - left
        isolated = same_slot and hi - lo == 2
        name = lexical(p["activity_name"], g["activity_name"])
        place = lexical(p["activity_place"], g["activity_place"])
        if not (isolated or (same_slot and anchors) or name >= 0.25 or place >= 0.5):
            return 0
        return 4 * name + 2 * place + int(same_slot) + int(isolated)

    best = a.assignment([[weight(i, j) for j in gg] for i in pp])
    return [(pp[ix], gg[jx]) for ix, jx in sorted(best.items())]


def candidates(k, raw, gold, meta):
    if not a.compare_adjacent(raw, {"chains": gold}, aliases=True)["json_valid"]:
        return None
    pred = a.strict_json(raw)["chains"]
    people, _ = a.person_map(pred, gold, True)
    official, extra = [], []
    for pi, ci in sorted(people.items()):
        pn, gn = pred[pi]["nodes"], gold[ci]["nodes"]
        aligned = a.node_map(pn, gn)
        matched = [(i, j) for i, (_, j) in sorted(aligned.items())]
        for origin, indices, dest in (
            ("official", matched, official),
            ("supplemental", supplement(pn, gn, aligned), extra),
        ):
            for i, ni in indices:
                g = gn[ni]["activity_name"].strip()
                p = pn[i]["activity_name"].strip()
                if a.norm(g) == a.norm(p):
                    continue
                dest.append(dict(id=k, ci=ci, ni=ni, actor=gold[ci]["person"]["person_name"],
                                 g=g, p=p, origin=origin, pi=pi, i=i,
                                 key=f"e5/{k}/{pi}/{ci}/{i}/{ni}", split="train",
                                 source=meta["source"], group=meta["split_group"],
                                 stage=meta["stage"], input_position=meta["position"]))
    return official + extra


def predictions(path):
    # A writer can still be flushing the last UTF-8 character or JSON field.
    lines = path.read_bytes().split(b"\n")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if number == len(lines):
                print("Deferring incomplete final row", file=sys.stderr)
                break
            raise
        yield data["id"], data["raw_output"]


def publish(path: Path, content: bytes):
    if path.exists() and path.read_bytes() == content:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)


def extract(directory, refs):
    dest, report = directory / "pairs.jsonl", directory / "extract.json"
    out, seen, invalid = [], {}, []
    for k, raw in predictions(directory / "pred.jsonl"):
        if k not in refs or not isinstance(raw, str):
            raise ValueError(f"Invalid training prediction {k}")
        fingerprint = digest(raw.encode())
        if k in seen:
            if seen[k] != fingerprint:
                raise ValueError(f"Conflicting predictions for {k}")
            continue
        seen[k] = fingerprint
        pairs = candidates(k, raw, *refs[k])
        if pairs is None:
            invalid.append(k)
            continue
        for pair in pairs:
            out.append(dict(no=len(out) + 1, **pair))
    history = list(map(list, seen.items()))
    if report.exists():
        previous = json.loads(report.read_bytes())["arrivals"]
        if previous != history[:len(previous)]:
            raise ValueError("Prediction prefix changed. Existing numbers are frozen.")
    if dest.exists():
        old = list(rows(dest))
        if old != out[:len(old)]:
            raise ValueError("Candidate prefix changed. Existing numbers are frozen.")
    summary = dict(predictions=len(seen), remaining=len(refs) - len(seen),
                   invalid_count=len(invalid), pairs=len(out),
                   origins=Counter(x["origin"] for x in out),
                   by_input_stage=Counter(x["stage"] for x in out))
    audit = dict(**summary, invalid_ids=invalid, arrivals=history)
    publish(dest, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out).encode())
    publish(report, (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode())
    return summary


if __name__ == "__main__":
    print(json.dumps(extract(HERE, references()), indent=2))
