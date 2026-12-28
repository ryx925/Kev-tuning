"""Build the frozen E5 inference input using only training examples."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "RL-test/datasets/activity_chains_refined_20261217"
TRAIN = DATA / "train.jsonl"
INDEX = DATA / "index.csv"
EXCLUSION = ROOT / "outputs/kev_solo/expanded_sources.jsonl"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return digest(" ".join(text.split()).lower().encode())


def train_rows():
    with INDEX.open(encoding="utf-8-sig", newline="") as infile:
        train_idx = [x for x in csv.DictReader(infile) if x["split"] == "train"]
    idx = {x["id"]: x for x in train_idx}
    data = list(rows(TRAIN))
    train = {x["id"]: x for x in data}
    if len(idx) != len(train_idx) or len(train) != len(data) or train.keys() != idx.keys():
        raise ValueError("Training index does not match train.jsonl one-to-one")
    for k, r in train.items():
        if text_hash(r["text"]) != idx[k]["text_sha256"]:
            raise ValueError(f"Training text differs from index for {k}")
    return train, idx


def rank(r):
    # Prefer inexpensive examples with several chances for a name mismatch.
    return (r["total_tokens"] - 72 * min(6, r["nodes"]) - 35 * min(4, r["located"]),
            r["prompt_tokens"], r["id"])


def select(train, idx, excluded):
    seen = {idx[k]["text_sha256"] for k in excluded if k in idx}
    pools = defaultdict(lambda: defaultdict(list))
    for k, record in train.items():
        meta = idx[k]
        if (k in excluded or meta["text_sha256"] in seen or not record["text"].strip()
                or int(meta["total_tokens"]) > 2048):
            continue
        nodes = [n for c in record["chains"] for n in c["nodes"]]
        located = sum(bool((n["activity_place"] or "").strip()) for n in nodes)
        if (not located or not any(len(c["nodes"]) > 1 for c in record["chains"])
                or any(not (n["activity_name"] or "").strip() for n in nodes)):
            continue
        item = {f: meta[f] for f in ("id", "split", "source", "split_group", "genre", "text_sha256")}
        item.update({f: int(meta[f]) for f in ("nodes", "edges", "prompt_tokens", "gold_tokens", "total_tokens")})
        item["located"] = located
        pools[meta["source"]][meta["split_group"]].append(item)
    pool_sizes = {}
    for source, groups in pools.items():
        pool_sizes[source] = dict(groups=len(groups), rows=sum(map(len, groups.values())))
        for group in groups.values():
            group.sort(key=rank, reverse=True)

    picks = []
    group_count, genre_count = Counter(), Counter()
    for stage, count, real in [(1, 100, 70), (2, 80, 50)]:
        for i in range(count):
            source = "real" if (i + 1) * real // count > i * real // count else "generated"
            groups = pools[source]
            for group in groups.values():
                while group and group[-1]["text_sha256"] in seen:
                    group.pop()
            options = [group for group in groups.values() if group]

            def priority(group):
                item = group[-1]
                return (group_count[item["split_group"]],
                        genre_count[source, item["genre"]] if source == "generated" else 0, rank(item))

            chosen = min(options, key=priority).pop()
            group_count[chosen["split_group"]] += 1
            genre_count[source, chosen["genre"]] += 1
            seen.add(chosen["text_sha256"])
            picks.append(dict(position=len(picks) + 1, stage=stage, **chosen))
    return picks, pool_sizes


def describe(items):
    return dict(count=len(items), source=Counter(x["source"] for x in items),
                group_count=len({x["split_group"] for x in items}),
                nodes=sum(x["nodes"] for x in items), located=sum(x["located"] for x in items),
                mean_prompt_tokens=round(sum(x["prompt_tokens"] for x in items) / len(items), 2),
                mean_gold_tokens=round(sum(x["gold_tokens"] for x in items) / len(items), 2),
                max_total_tokens=max(x["total_tokens"] for x in items))


def main():
    train, idx = train_rows()
    excluded = {r["id"] for r in rows(EXCLUSION)}
    picks, pool_sizes = select(train, idx, excluded)
    keys = [r["id"] for r in picks]
    assert not set(keys) & excluded
    assert len(keys) == len(set(keys)) == len({idx[k]["text_sha256"] for k in keys}) == 180
    assert all(idx[k]["split"] == "train" for k in keys)
    assert Counter(r["source"] for r in picks[:100]) == {"real": 70, "generated": 30}
    assert Counter(r["source"] for r in picks) == {"real": 120, "generated": 60}
    blob = "".join(json.dumps(dict(id=k, text=train[k]["text"]), ensure_ascii=False,
                              separators=(",", ":")) + "\n" for k in keys).encode()
    meta = dict(
        train_file=TRAIN.relative_to(ROOT).as_posix(), index_file=INDEX.relative_to(ROOT).as_posix(),
        excluded_file=EXCLUSION.relative_to(ROOT).as_posix(), train_count=len(train),
        excluded_train_count=len(set(train) & excluded), eligible=pool_sizes,
        selection=[
            "Train only. Exclude existing IDs and their training text hashes. Require a multi-node chain, nonempty activity names and at least one nonblank place.",
            "Hash is SHA-256 of lowercased, whitespace-collapsed UTF-8 text. Unique IDs and hashes.",
            "Interleave sources at stage quotas 70 real + 30 generated, then 50 real + 30 generated.",
            "Choose the least represented available split_group within source. For generated ties prefer the least represented genre.",
            "Restrict the pool to total_tokens <= 2048. Break ties by ascending total_tokens - 72*min(nodes,6) - 35*min(located,4), prompt_tokens, id.",
            "All token counts are index estimates. Inputs have only id and text."
        ],
        stage1=describe(picks[:100]), stage2=describe(picks[100:]), all=describe(picks),
        inputs_sha256=digest(blob), records=picks)
    dest = HERE / "inputs.jsonl"
    if dest.exists() and dest.read_bytes() != blob:
        raise ValueError("Refusing to change frozen inference order")
    if not dest.exists():
        dest.write_bytes(blob)
    (HERE / "selection.json").write_bytes((json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in meta.items() if k not in ("records", "selection")}, indent=2))


if __name__ == "__main__":
    main()
