"""CPU-only cross-source scoring against the frozen adjacent SFT snapshot.

Run 'python score.py --audit-only' before generation. Run 'python score.py'
for a complete 200-row predictions.jsonl. Input order does not matter. Outputs
retain complete strict scores and diagnostics but do not duplicate passages.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
DATA = HERE / "input"
TEST = DATA / "generalization"
HOME = Path(r"\\wsl.localhost\Ubuntu-24.04\home\administrator") if os.name == "nt" else Path.home()
RUN = HOME / "projects/RL-test/sft/run_refined_4b_B_2173ed7"
SRC = RUN / "source_snapshot/src"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
from trip_chain.evaluation import adjacent as adj
from trip_chain.evaluation.chain_f1 import aggregate

SEED, REPS = 20261227, 5000
CHECKSUMS = "4bf9e150b8e06cecd460ec17a43a6f702a6a746c3fee68f54a1186fd03b080dc"
SCORER = "b8a344fd62899e4cfd532a7ba91b10340bb934ad0a7dde84c6fa3737e9d8cc22"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return adj.strict_json(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [adj.strict_json(row) for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def save_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def tokens(text):
    return tuple(re.findall("[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold()))


def windows(seq):
    return set(zip(*(seq[i:] for i in range(12))))


def overlaps(test):
    """Recompute intersections using the actual frozen train, validation and test inputs."""
    ids, texts, norm, grams = set(), set(), set(), {}
    for r in test:
        t = tokens(r["text"])
        w = windows(t)
        check(r["id"] not in ids and t not in norm and not any(x in grams for x in w),
              f"Internal duplicate, normalized text or 12-token overlap: {r['id']}")
        ids.add(r["id"])
        texts.add(r["text"])
        norm.add(t)
        grams.update(dict.fromkeys(w, r["id"]))
    cfg = read(RUN / "config.json")
    report = {}
    for split, name in [("train", "all"), ("validation", "validation"), ("test", "test")]:
        file = RUN / f"dataset/{name}_annotations.jsonl"
        sample = rows(file)
        digest = sha(file)
        check(digest == cfg[f"{split}_sha256"] and len(sample) == cfg[f"{split}_records"],
              f"Frozen dataset changed: {file}")
        shared = set()
        seen_norm = set()
        for r in sample:
            ts = tokens(r["text"])
            seen_norm.add(ts)
            shared.update(grams[w] for w in windows(ts) if w in grams)
        counts = dict(shared_ids=len(ids.intersection(r["id"] for r in sample)),
                      exact_texts=len(texts.intersection(r["text"] for r in sample)),
                      normalized_texts=len(norm & seen_norm), new_docs_matching_12_tokens=len(shared))
        check(not any(counts.values()), f"Overlap with SFT {split}: {counts}")
        report[split] = dict(rows=len(sample), sha256=digest, **counts)
    return report


def describe(chains):
    sizes = [len(c["nodes"]) for c in chains]
    edges = [e for c in chains for e in c["edges"]]
    return dict(chains=len(chains), nodes=sum(sizes), edges=len(edges),
                max_chain=max(sizes, default=0),
                with_travel_attributes=sum(any(e[k] is not None for k in adj.ATTRS) for e in edges))


def audit():
    check(sha(DATA / "SHA256SUMS") == CHECKSUMS, "Unexpected SHA256SUMS version")
    expected = dict((name, digest) for digest, name in
                    (s.split(maxsplit=1) for s in (DATA / "SHA256SUMS").read_text().splitlines()))
    files = [TEST / n for n in ("inputs.jsonl", "test.jsonl", "index.csv")]
    files += [DATA / n for n in ("README.md", "manifest.json", "overlap_check.json", "system_prompt.txt")]
    hashes = {p.relative_to(DATA).as_posix(): sha(p) for p in files}
    check(all(h == expected[p] for p, h in hashes.items()), "Evaluation input checksum mismatch")
    code = {str(p.relative_to(SRC).as_posix()): sha(p)
            for p in sorted((SRC / "trip_chain").rglob("*.py"))}
    check(Path(adj.__file__).resolve() == (SRC / "trip_chain/evaluation/adjacent.py").resolve()
          and sha(Path(adj.__file__)) == SCORER, "Wrong frozen scorer")
    manifest = read(DATA / "manifest.json")
    test, inputs = rows(TEST / "test.jsonl"), rows(TEST / "inputs.jsonl")
    with (TEST / "index.csv").open(encoding="utf-8-sig", newline="") as handle:
        index = list(csv.DictReader(handle))
    ids = {g["id"] for g in test}
    check(len(ids) == len(test) == len(inputs) == len(index) == 200, "Expected 200 unique references")
    median = statistics.median(int(r["word_count"]) for r in index)
    totals, sources, by_genre = Counter(), Counter(), defaultdict(Counter)
    for r, g, x in zip(index, test, inputs, strict=True):
        rid = r["id"]
        check(rid == g["id"] and r["split"] == "generalization"
              and x == {"id": rid, "text": g["text"]}, f"Input mismatch: {rid}")
        adj.validate_adjacent_gold({"chains": g["chains"]})
        wc = int(r["word_count"])
        check(wc == len(g["text"].split()), f"Word count mismatch: {rid}")
        stats = describe(g["chains"])
        length = stats.pop("max_chain")
        counts = dict(records=1, word_count=wc, empty=int(not g["chains"]), with_edges=int(stats["edges"] > 0),
                      with_5plus_node_chain=int(length >= 5), **stats)
        totals.update(counts)
        by_genre[r["genre"]].update(counts)
        sources[r["source_code"]] += 1
        r.update(word_count=wc, text_length="short" if wc <= median else "long",
                 long_chain="5plus" if length >= 5 else "under5", empty="nonempty" if g["chains"] else "empty")
    check(dict(totals) == manifest["generalization"] and sources == manifest["generalization_sources"]
          and dict(by_genre) == manifest["generalization_by_group"], "Manifest counts mismatch")
    config = read(HERE / "inference_config.json")
    original = read(RUN / "evaluations/test/epoch-3/config.json")
    check(set(config["order"]) == ids and len(config["order"]) == len(ids)
          and config["system_sha256"] == hashes["system_prompt.txt"]
          and config["user_sha256"] == sha(RUN / "user_prompt.txt") == original["user_prompt_sha256"]
          and config["inputs_sha256"] == hashes["generalization/inputs.jsonl"]
          and config["adapter_sha256"] == original["adapter_sha256"]
          and config["model"] == original["model"], "Inference configuration mismatch")
    info = dict(reference_status=manifest["annotation_status"], evaluation_files_sha256=hashes,
                sha256sums_sha256=CHECKSUMS, evaluation_files_verified=len(hashes),
                scope="Generalization evaluation only; no supplemental corpus loaded.",
                dataset=manifest["dataset"], sample_totals=totals, genre_counts=by_genre,
                sources=sources, word_count_median=median, snapshot=str(SRC), snapshot_sha256=code,
                scorer="adjacent.compare_adjacent with aliases=True; invalid output scored as empty prediction",
                score_py_sha256=sha(Path(__file__)), inference_config_sha256=sha(HERE / "inference_config.json"),
                adapter_sha256=config["adapter_sha256"], system_prompt_changed_from_sft=(
                    config["system_sha256"] != original["system_prompt_sha256"]),
                dependencies=dict(python=sys.version.split()[0], scipy=scipy.__version__, numpy=np.__version__),
                overlaps=overlaps(test), internal_duplicate_ids_or_texts_or_12_token_matches=0,
                normalization="NFKC then casefold, [a-z0-9]+ tokens, contiguous 12-token windows",
                limitations="Cannot exclude paraphrases, common authors, or pretraining exposure.")
    return index, test, info, config["limit"]


def predict_index(records, required, limit):
    by_id = {}
    for r in records:
        rid = r["id"]
        check(rid not in by_id and rid in required, f"Duplicate or unknown prediction: {rid}")
        check(isinstance(r["raw_output"], str) and type(r["hit_token_limit"]) is bool
              and type(r["new_tokens"]) is int and 0 < r["new_tokens"] <= limit
              and (not r["hit_token_limit"] or r["new_tokens"] == limit), f"Bad prediction fields: {rid}")
        by_id[rid] = r
    check(set(by_id) == required, f"Incomplete predictions: {len(by_id)}/{len(required)}")
    return by_id


def grade(meta, gold, pred):
    raw = pred["raw_output"]
    ref = {"chains": gold["chains"]}
    score = adj.compare_adjacent(raw, ref, aliases=True)
    valid = score["json_valid"]
    error = ""
    try:
        parsed = adj.strict_json(raw)
    except (ValueError, TypeError, RecursionError):
        parsed, error = None, "json_parse"
    if not valid and not error:
        error = "schema"
    pc = parsed["chains"] if valid else []
    empty = not ref["chains"]
    status = "invalid" if not valid else ("nonempty" if pc else "empty")
    graph = score["graph_diagnostics"]
    record = dict(**meta, pred_status=status, json_valid=int(valid), error=error,
                  exact_match=int(score["exact_match"]), hit_token_limit=int(pred["hit_token_limit"]),
                  new_tokens=pred["new_tokens"], prompt_tokens=pred.get("prompt_tokens", ""),
                  gold_empty=int(empty), empty_correct=int(empty and valid and not pc),
                  empty_false_positive=int(empty and bool(pc)), empty_invalid=int(empty and not valid),
                  nonempty_missed=int(not empty and valid and not pc),
                  nonempty_invalid=int(not empty and not valid),
                  graph_issue=int(any(v for k, v in graph.items() if k != "aliases")), **graph)
    for side, chains in [("ref", ref["chains"]), ("pred", pc)]:
        record.update({side + "_" + k: v for k, v in describe(chains).items()})
    return record, score


def intervals(scores, rng):
    """Resample entire passages. Preserve the TP/predicted/reference triples jointly."""
    keys = list(scores[0]["metrics"])
    n = len(scores)
    data = np.array([[[s["metrics"][m][k] for k in ("tp", "predicted", "gold")]
                      for m in keys] for s in scores], dtype=np.int64)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    sums = (weights @ data.reshape(n, -1)).reshape(REPS, len(keys), 3)
    results = {}
    for k, values in zip(keys, sums.transpose(1, 0, 2), strict=True):
        tp, p, g = values.T
        den = p + g
        f1 = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0)
        results[k] = np.quantile(f1, [.025, .975]).tolist() if g.sum() else [None, None]
    return results


def ratio(a, b):
    return a / b if b else None


def summarize(records, scores):
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups["overall", "all"].append(i)
        for dim in ("genre", "source_code", "text_length", "long_chain", "empty"):
            groups[dim, r[dim]].append(i)
    rng = np.random.default_rng(SEED)
    wide, long = [], []
    for (dim, name), indices in groups.items():
        rs, ss = [records[i] for i in indices], [scores[i] for i in indices]
        agg = aggregate(ss)
        n = len(ss)
        group = dict(dimension=dim, group=name, n=n)
        ci = intervals(ss, rng)
        for metric, m in agg["metrics"].items():
            lo, hi = ci[metric]
            long.append(dict(dimension=dim, group=name, n=n, metric=metric, **m,
                             f1_low=lo, f1_high=hi, precision_defined=bool(m["predicted"]),
                             recall_defined=bool(m["gold"]), f1_defined=bool(m["predicted"] + m["gold"])))
            group[metric + "_f1"] = m["f1"] if (m["predicted"] + m["gold"]) else None
        group.update(overall_low=ci["overall"][0], overall_high=ci["overall"][1])
        for field in ("word_count", "json_valid", "exact_match", "hit_token_limit", "new_tokens",
                      "gold_empty", "empty_correct", "empty_false_positive", "empty_invalid",
                      "nonempty_missed", "nonempty_invalid", "graph_issue", *agg["graph_diagnostics"],
                      "ref_chains", "ref_nodes", "ref_edges", "pred_chains", "pred_nodes", "pred_edges"):
            group[field] = sum(r[field] for r in rs)
        e = group["gold_empty"]
        group.update(valid_rate=group["json_valid"] / n, invalid=n - group["json_valid"],
                     parse_errors=sum(r["error"] == "json_parse" for r in rs),
                     schema_errors=sum(r["error"] == "schema" for r in rs),
                     empty_false_positive_rate=ratio(group["empty_false_positive"], e),
                     empty_failure_rate=ratio(group["empty_false_positive"] + group["empty_invalid"], e),
                     nonempty_miss_rate=ratio(group["nonempty_missed"] + group["nonempty_invalid"], n - e),
                     mean_new_tokens=group["new_tokens"] / n)
        check(group["empty_correct"] + group["empty_false_positive"] + group["empty_invalid"] == e
              and group["invalid"] == group["parse_errors"] + group["schema_errors"]
              and group["pred_nodes"] == agg["metrics"]["activity_name"]["predicted"]
              and group["ref_nodes"] == agg["metrics"]["activity_name"]["gold"]
              and group["pred_edges"] == agg["metrics"]["edge_only"]["predicted"]
              and group["ref_edges"] == agg["metrics"]["edge_only"]["gold"], f"Count mismatch: {dim}/{name}")
        wide.append(group)
    return wide, long


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--predictions", type=Path, default=HERE / "predictions.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "scores")
    args = parser.parse_args()
    index, test, info, limit = audit()
    print("Verified inputs, SHA-256, IDs, references and SFT overlap checks.", info["sample_totals"])
    out = args.out
    if args.audit_only:
        out.mkdir(parents=True, exist_ok=True)
        save(out / "input_audit.json", info)
        return
    digest = sha(args.predictions)
    predictions = predict_index(rows(args.predictions), {r["id"] for r in index}, limit)
    check(sha(args.predictions) == digest, "Prediction file changed while scoring")
    info.update(predictions_sha256=digest, predictions=len(predictions))
    evaluated = [grade(meta, gold, predictions[meta["id"]]) for meta, gold in zip(index, test, strict=True)]
    records, scores = zip(*evaluated)
    groups, metrics = summarize(records, scores)
    summary = dict(overall=groups[0], metrics=aggregate(scores)["metrics"],
                   annotation_status=info["reference_status"],
                   aggregation="Micro F1 from summed fact counts. Snapshot counts invalid outputs as empty for metrics.",
                   uncertainty=dict(method="Passage percentile bootstrap within each group", replicates=REPS,
                                    seed=SEED, level=.95, zero_denominator="snapshot F1=0",
                                    caveat="No CI without reference support. Does not estimate source or seed variation."),
                   group_rules=dict(text_length="short <= 311 words, long >= 312 (median 311.5)",
                                    long_chain="5plus if any reference chain has at least five nodes",
                                    empty="Reference has zero chains. Invalid outputs counted separately from valid empty."),
                   diagnostics=dict(empty_false_positive_rate="valid nonempty / all empty references",
                                    empty_failure_rate="valid nonempty or invalid / all empty references",
                                    nonempty_miss_rate="valid empty or invalid / all nonempty references",
                                    graph_issue="Samples with structural flags excluding alias matches",
                                    invalid_ids=[r["id"] for r in records if not r["json_valid"]],
                                    hit_limit_ids=[r["id"] for r in records if r["hit_token_limit"]],
                                    empty_false_positive_ids=[r["id"] for r in records if r["empty_false_positive"]]))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "audit.json", info)
    save(out / "summary.json", summary)
    save_csv(out / "groups.csv", groups)
    save_csv(out / "metrics.csv", metrics)
    with (out / "scores.jsonl").open("w", encoding="utf8") as f:
        for r, s in evaluated:
            f.write(json.dumps(dict(id=r["id"], **s), ensure_ascii=False) + "\n")
    save_csv(out / "per_item.csv",
             [{**r, **{m + "_" + field: val for m, v in s["metrics"].items() for field, val in v.items()}}
              for r, s in evaluated])
    print("Written", out)
    for g in groups:
        print(g["dimension"], g["group"], g["n"], "overall F1", g["overall_f1"],
              "valid", g["json_valid"], "empty FP", g["empty_false_positive"], "/", g["gold_empty"])


if __name__ == "__main__":
    main()
