"""CPU-only rescore of the 715 public records. No generation or access to private records."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "RL-test/sft/code/src"
OLD = ROOT / "outputs/sft_cross_genre"
ALL = ROOT / "outputs/cross_all"
DATA = ALL / "input"
S = ALL / "scores"
audit = json.loads((S / "audit.json").read_text(encoding="utf8"))


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for name, digest in audit["snapshot_sha256"].items():
    check(sha(CODE / name) == digest, name)
check(sha(ALL / "score_all.py") == audit["score_all_sha256"], "score_all.py")
check(sha(OLD / "score.py") == audit["historical_score_py_sha256"], "score.py")

# Import the verified local snapshot first. Bypass the historical WSL-only data audit.
sys.path[:0] = [str(CODE), str(ALL)]
from trip_chain.evaluation import adjacent
import score_all as original
sys.path.remove(str(original.previous.SRC))
check(original.adj is adjacent and Path(adjacent.__file__).resolve() ==
      CODE / "trip_chain/evaluation/adjacent.py", "Scorer path")
read, rows, table = original.read, original.rows, original.csv_rows
manifest = read(DATA / "manifest.json")
summary = read(S / "summary.json")
expected = {name: digest for digest, name in
            (line.split() for line in (DATA / "SHA256SUMS").read_text().splitlines())}
check(sha(DATA / "SHA256SUMS") == audit["sha256sums_sha256"], "checksum manifest")
for name in ("manifest.json", "generalization/index.csv", "generalization/test.jsonl",
             "generalization/inputs.jsonl", "supplemental/index_515.csv",
             "supplemental/public_515.jsonl", "sources/attribution_715.csv"):
    check(sha(DATA / name) == expected[name], name)
    if name.startswith("generalization/"):
        check(sha(OLD / "input" / name) == expected[name], name)


def keyed(items, count):
    result = {item["id"]: item for item in items}
    check(len(result) == count == len(items), ("IDs", len(items), len(result), count))
    return result


def compare_table(path, recomputed):
    saved = table(path)
    check(len(saved) == len(recomputed), path)
    for i, (a, b) in enumerate(zip(saved, recomputed, strict=True)):
        as_csv = {k: "" if v is None else str(v) for k, v in b.items()}
        check(a == as_csv, (path, i, set(a.items()) ^ set(as_csv.items())))


attribution = keyed(table(DATA / "sources/attribution_715.csv"), 715)
examples = {}
seen, normalized, grams = set(), set(), set()
for part, n, ref_path, idx_path, inp, pred, config in [
    ("generalization", 200, "generalization/test.jsonl", "generalization/index.csv",
     DATA / "generalization/inputs.jsonl", OLD / "predictions.jsonl", OLD / "inference_config.json"),
    ("public", 515, "supplemental/public_515.jsonl", "supplemental/index_515.csv",
     ALL / "inputs_public.jsonl", ALL / "pred_public.jsonl", ALL / "config_public.json")]:
    for name, path in {"reference": DATA / ref_path, "index": DATA / idx_path, "inputs": inp,
                       "predictions": pred, "config": config}.items():
        check(sha(path) == audit["files"][part][name + "_sha256"], (part, name))
    refs = keyed(rows(DATA / ref_path), n)
    meta = keyed(table(DATA / idx_path), n)
    inputs = keyed(rows(inp), n)
    predictions = keyed(rows(pred), n)
    cfg = read(config)
    check(set(refs) == set(meta) == set(inputs) == set(predictions) == set(cfg["order"])
          and len(cfg["order"]) == n and cfg["inputs_sha256"] == sha(inp), part)
    check(not set(refs) & seen and cfg["limit"] == 4608, part)
    seen.update(refs)
    examples[part] = []
    for rid, ref in refs.items():
        text = ref["text"]
        check(inputs[rid] == {"id": rid, "text": text}, rid)
        source = attribution[rid]
        md = meta[rid]
        check(source["待标注正文SHA256"] == hashlib.sha256(text.encode()).hexdigest()
              and source["采样组"] == md["genre"] and source["来源代码"] == md["source_code"]
              and source["英文词数"] == md["word_count"] == str(len(text.split())), rid)
        tokens = original.previous.tokens(text)
        windows = original.previous.windows(tokens)
        check(tokens not in normalized and grams.isdisjoint(windows), ("overlap", rid))
        normalized.add(tokens)
        grams.update(windows)
        largest = max((len(c["nodes"]) for c in ref["chains"]), default=0)
        md.update(word_count=len(text.split()), text_length="short" if len(text.split()) <= 311 else "long",
                  long_chain="5plus" if largest >= 5 else "under5", empty="nonempty" if largest else "empty")
        examples[part].append((md, ref))
    counts = original.count_references(examples[part])
    check(counts == audit["reference_counts"][part] and
          counts["totals"] == manifest["generalization" if part == "generalization" else "public_supplemental"], part)
check(seen == set(attribution), "public attribution IDs")
check(original.count_references(examples["generalization"] + examples["public"]) ==
      audit["reference_counts"]["all"], "reference totals")
records, scores = original.evaluate(examples, {"files": {k: {} for k in examples}}, 4608, progress=False)
check(set(keyed(records, 715)) == seen, "scored IDs")
score_rows = [dict(id=r["id"], **s) for r, s in zip(records, scores, strict=True)]
item_rows = [{**r, **{f"{m}_{k}": v for m, vals in s["metrics"].items() for k, v in vals.items()}}
             for r, s in zip(records, scores, strict=True)]
for path, n in [(S, 715), (OLD / "scores", 200)]:
    check(keyed(rows(path / "scores.jsonl"), n) == keyed(score_rows[:n], n), path)
    omitted = {"partition", "engine", "batch_size", "batch_seed"} if n == 200 else set()
    compare_table(path / "per_item.csv", [{k: v for k, v in obj.items() if k not in omitted}
                                         for obj in item_rows[:n]])
    check(original.aggregate(scores[:n])["metrics"] == read(path / "summary.json")["metrics"], path)

groups, metrics, reps = original.summarize(records, scores, progress=False)
coverage = original.coverage(records, manifest, audit)
for filename, data in [("groups.csv", groups), ("metrics.csv", metrics), ("coverage.csv", coverage)]:
    compare_table(S / filename, data)
check(groups[0] == summary["overall"] and coverage == summary["genre_coverage"], "overall or coverage")
check(sum(row["missing_references"] for row in coverage) == summary["remaining"] ==
      summary["restricted_missing"] == manifest["restricted_supplemental"]["records"] == 335
      and summary["scored"] == len(records) == 715 and summary["declared"] == 1050
      and sum(row["pending_predictions"] for row in coverage) == 0, "missing")
for part, counts in summary["partition_coverage"].items():
    n = sum(r["partition"] == part for r in records)
    check(counts == {"expected": original.PARTS[part], "scored": n, "missing": original.PARTS[part] - n}, part)
for flag, key in [("invalid_ids", "error"), ("hit_limit_ids", "hit_token_limit"),
                  ("empty_false_positive_ids", "empty_false_positive")]:
    check(summary["diagnostics"][flag] == [r["id"] for r in records if r[key]], flag)
for r, s in zip(records, scores, strict=True):
    m = s["metrics"]
    for field in ("tp", "predicted", "gold"):
        check(m["overall"][field] == sum(m[k][field] for k in ("person", "activity", "travel", "time"))
              == m["content"][field] + m["edge_only"][field], (r["id"], field))
    check(s["json_valid"] or all(v["predicted"] == 0 for v in m.values()), r["id"])

report = dict(status="matched", scored=len(records), unique_public_ids=len(seen),
              excluded_restricted=335, internal_shared_12_token_windows=0, duplicate_normalized_texts=0,
              scorer_sha256=sha(Path(adjacent.__file__)), source_files_checked=len(audit["snapshot_sha256"]),
              metric_count=len(scores[0]["metrics"]), per_item_metric_triples=sum(len(s["metrics"]) for s in scores),
              status_counts=Counter(r["pred_status"] for r in records),
              parse_errors=[r["id"] for r in records if r["error"] == "json_parse"],
              schema_errors=[r["id"] for r in records if r["error"] == "schema"],
              graph_issues=[r["id"] for r in records if r["graph_issue"]],
              bootstrap_replicates=reps, group_rows_checked=len(groups), metric_rows_checked=len(metrics),
              coverage=coverage, metrics=original.aggregate(scores)["metrics"],
              groups=[g for g in groups if g["dimension"] in ("overall", "partition", "genre", "partition_genre")])
Path(__file__).with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print({k: v for k, v in report.items() if k not in {"coverage", "metrics", "groups"}})
for g in report["groups"]:
    print(g["dimension"], g["group"], *(g[k] for k in ("n", "json_valid", "overall_tp", "overall_predicted",
                                                         "overall_gold", "overall_f1")))
