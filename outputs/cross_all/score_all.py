"""CPU-only extended scoring for the frozen adjacent SFT evaluation.

python score_all.py --audit-only   # validate references, historical predictions and provenance
python score_all.py --progress     # allow supplemental predictions in flight, scores_progress/
python score_all.py                # require every available input (715 or 1,050), scores/
python score_all.py --require-full # additionally require all 1,050

Reads the sibling sft_cross_genre evaluation. Does not extract archives or
read credentials. No passage, candidate text or person name is copied to output.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "sft_cross_genre"
DATA = ROOT / "input"
SUPP = DATA / "supplemental"
sys.path.insert(0, str(OLD))
import score as previous
from score import adj, aggregate, check, describe, grade, predict_index, read, rows, save, save_csv, sha

PARTS = {"generalization": 200, "public": 515, "restricted": 335}
PREV_SCORER = "cdb890de59c03123c25880fb1ee07d0da54edc5e2b0988412bbaa53d77ac88af"
PREV_SCORES = "6c6ec7538d1e93bfaa6520dcbed08b790af4fca854a665166f7a3b249f58d7d2"
PREV_PREDS = "c0755488290cd760569ab92a48f40e5d6bbdb1e6dc9ce669f06100dbfefc8bb7"
LENGTH_THRESHOLD = 311.5  # Original 200-document median. Same bins in every partition.
MODEL_FIELDS = ("revision", "model", "checkpoint", "adapter_sha256", "system_sha256",
                "user_sha256", "temperature", "top_p", "top_k", "limit", "thinking",
                "merged_in_memory", "dtype")


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def count_references(examples):
    totals, genres, sources = Counter(), defaultdict(Counter), Counter()
    for meta, gold in examples:
        features = describe(gold["chains"])
        largest = features.pop("max_chain")
        one = dict(records=1, word_count=meta["word_count"], empty=int(not gold["chains"]),
                   with_edges=int(bool(features["edges"])), with_5plus_node_chain=int(largest >= 5),
                   **features)
        totals.update(one)
        genres[meta["genre"]].update(one)
        sources[meta["source_code"]] += 1
    return dict(totals=dict(totals), genres={k: dict(v) for k, v in genres.items()}, sources=dict(sources))


def load_supplement(part, meta_path, ref_path, original_config, ndocs):
    source_meta = csv_rows(meta_path)
    refs = rows(ref_path)
    ref_ids = {r["id"] for r in refs}
    index = {r["id"]: r for r in source_meta}
    check(len(refs) == len(ref_ids) == len(source_meta) == len(index) == ndocs and set(index) == ref_ids,
          f"{part}: duplicate/missing IDs")
    examples = []
    for r in refs:
        rid = r["id"]
        record = index[rid]
        check(set(r) == {"id", "text", "chains"} and record.get("split", "supplemental") == "supplemental",
              f"{part}: unexpected fields or split for {rid}")
        adj.validate_adjacent_gold({"chains": r["chains"]})
        wc = int(record["word_count"])
        check(wc == len(r["text"].split()), f"Word count mismatch: {rid}")
        length = max((len(c["nodes"]) for c in r["chains"]), default=0)
        meta = dict(id=rid, split="supplemental", genre=record["genre"], source_code=record["source_code"],
                    word_count=wc, text_length="short" if wc <= LENGTH_THRESHOLD else "long",
                    long_chain="5plus" if length >= 5 else "under5", empty="nonempty" if r["chains"] else "empty")
        examples.append((meta, r))
    audit = dict(reference_sha256=sha(ref_path), index_sha256=sha(meta_path))
    prompt_file = ROOT / f"inputs_{part}.jsonl"
    config_file = ROOT / f"config_{part}.json"
    if prompt_file.is_file():
        x = rows(prompt_file)
        check(len(x) == len(refs) and {q["id"]: q for q in x} ==
              {r["id"]: dict(id=r["id"], text=r["text"]) for r in refs}, f"{part}: prompts do not match")
        audit["inputs_sha256"] = sha(prompt_file)
    if config_file.is_file():
        cfg = read(config_file)
        mismatch = [f for f in MODEL_FIELDS if cfg.get(f) != original_config[f]]
        check(not mismatch, f"{part}: inference mismatch {mismatch}")
        check(len(cfg["order"]) == ndocs and set(cfg["order"]) == ref_ids and
              cfg["inputs_sha256"] == audit.get("inputs_sha256"), f"{part}: prompt digest or order mismatch")
        audit.update(config_sha256=sha(config_file), model_fields_match=True, configured_batch=cfg.get("batch"),
                     configured_seed=cfg.get("seed"))
    else:
        audit["model_fields_match"] = None
    return examples, audit


def raw_reconstruction(files):
    """Reconstruct the exact released row order in memory and check only the digests."""
    by_id = {}
    for p in files:
        for line in p.read_bytes().splitlines(keepends=True):
            rid = json.loads(line)["id"]
            check(rid not in by_id, f"Duplicate release ID {rid}")
            by_id[rid] = line
    return hashlib.sha256(b"".join(by_id[i] for i in sorted(by_id))).hexdigest()


def audit_sources(allow_incomplete, require_full):
    check(Path(previous.__file__).resolve() == OLD / "score.py" and sha(OLD / "score.py") == PREV_SCORER,
          "Unexpected sibling scorer version")
    index, gold, prev, limit = previous.audit()
    check(prev["word_count_median"] == LENGTH_THRESHOLD, "Changed median in historical set")
    check((DATA / "SHA256SUMS").read_text() == (previous.DATA / "SHA256SUMS").read_text(),
          "Unexpected release SHA256SUMS")
    expected = {n: h for h, n in (line.split() for line in (DATA / "SHA256SUMS").read_text().splitlines())}
    manifest = read(DATA / "manifest.json")
    checkfiles = list(prev["evaluation_files_sha256"]) + ["supplemental/index_515.csv", "supplemental/public_515.jsonl"]
    hashes = {k: sha(DATA / k) for k in checkfiles}
    check(all(h == expected[k] for k, h in hashes.items()), "Changed input checksums")
    cfg = read(OLD / "inference_config.json")
    examples = {"generalization": list(zip(index, gold, strict=True))}
    provenance = {"generalization": dict(reference_sha256=hashes["generalization/test.jsonl"],
                  index_sha256=hashes["generalization/index.csv"], inputs_sha256=hashes["generalization/inputs.jsonl"],
                  config_sha256=prev["inference_config_sha256"], batch=cfg["batch"], seed=cfg["seed"])}
    for name, n in list(PARTS.items())[1:]:
        f, idx = SUPP / f"{name}_{n}.jsonl", SUPP / f"index_{n}.csv"
        if name == "restricted" and not (f.is_file() and idx.is_file()):
            check(not require_full, "All 1,050 requested, but restricted references or index absent")
            check(allow_incomplete or not (f.exists() or idx.exists() or (ROOT / "pred_restricted.jsonl").exists()),
                  "Restricted data is partial. Use --progress only for a provisional snapshot.")
            continue
        examples[name], provenance[name] = load_supplement(name, idx, f, cfg, n)
    summary = {p: count_references(items) for p, items in examples.items()}
    for p in summary:
        key = p + "_supplemental" if p != "generalization" else p
        check(summary[p]["totals"] == manifest[key], f"{p}: summary inconsistent with upstream")
    added = examples["public"] + examples.get("restricted", [])
    merged = examples["generalization"] + added
    summary["supplemental"] = count_references(added)
    summary["all"] = count_references(merged)
    test_sources = set(summary["generalization"]["sources"])
    add_sources = Counter(summary["supplemental"]["sources"])
    check(test_sources.isdisjoint(add_sources) and add_sources <= Counter(manifest["supplemental_sources"]),
          "Changed held-out source allocation")
    check(all(Counter(v) <= Counter(manifest["supplemental_by_group"][g])
              for g, v in summary["supplemental"]["genres"].items()), "Unexpected genre counts")
    restored = None
    if "restricted" in examples:
        check(summary["supplemental"]["totals"] == manifest["supplemental"] and
              summary["all"]["totals"] == manifest["full"] and
              summary["supplemental"]["genres"] == manifest["supplemental_by_group"] and
              dict(add_sources) == manifest["supplemental_sources"], "Full dataset differs from manifest")
        parts = [SUPP / "public_515.jsonl", SUPP / "restricted_335.jsonl"]
        restored = dict(supplemental_850=raw_reconstruction(parts),
                        all_1050=raw_reconstruction(parts + [DATA / "generalization/test.jsonl"]))
        check(restored == manifest["reconstruction_sha256"], "Full row hashes differ from publisher's release")
    overlap = previous.overlaps([g for meta, g in merged])
    audit = dict(dataset=manifest["dataset"], reference_status=manifest["annotation_status"],
                 reference_counts=summary, reconstruction_sha256=restored,
                 restricted_reference_available="restricted" in examples,
                 release_aggregate=manifest["full"], all_declared_sources=manifest["supplemental_sources"],
                 sha256sums_sha256=sha(DATA / "SHA256SUMS"), evaluation_files_sha256=hashes,
                 files=provenance, inference_settings={k: cfg[k] for k in MODEL_FIELDS},
                 historical_snapshot=prev["snapshot"], snapshot_sha256=prev["snapshot_sha256"],
                 scorer=prev["scorer"], historical_score_py_sha256=PREV_SCORER, score_all_sha256=sha(Path(__file__)),
                 dependencies=prev["dependencies"], overlaps=overlap, checked_reference_count=len(merged),
                 internal_duplicate_ids_or_texts_or_12_token_matches=0, normalization=prev["normalization"],
                 limitations=prev["limitations"])
    return examples, audit, manifest, limit


def evaluate(examples, audit, limit, *, progress, audit_only=False):
    check(sha(OLD / "scores/scores.jsonl") == PREV_SCORES, "Historical score rows changed")
    oldscores = {x["id"]: x for x in rows(OLD / "scores/scores.jsonl")}
    records, scores = [], []
    for part, items in examples.items():
        allowed = {m["id"] for m, _ in items}
        test = part == "generalization"
        path = OLD / "predictions.jsonl" if test else ROOT / f"pred_{part}.jsonl"
        if not test and (audit_only or (progress and not path.is_file())):
            continue
        check(path.is_file(), f"Missing {path.name}; --progress permits partial supplemental predictions")
        # A single immutable snapshot even when generation atomically replaces the file.
        snapshot = path.read_bytes()
        digest = hashlib.sha256(snapshot).hexdigest()
        check(not test or digest == PREV_PREDS, "Historical predictions changed")
        pred_rows = [adj.strict_json(line) for line in snapshot.decode("utf-8-sig").splitlines() if line.strip()]
        got = {x["id"] for x in pred_rows}
        check(got <= allowed, f"{part}: unknown prediction IDs")
        pred = predict_index(pred_rows, got if progress and not test else allowed, limit)
        audit["files"][part].update(
            predictions=len(pred), missing=len(allowed) - len(pred), predictions_sha256=digest,
            engines=dict(Counter(x.get("engine","batched") for x in pred_rows)),
            batch_sizes=dict(Counter(str(x.get("batch_size","unknown")) for x in pred_rows)),
            continuous_runs={f.name: sha(f) for f in ROOT.glob(f"continuous_{part}_*.json")})
        for meta, gold in items:
            rid = meta["id"]
            if rid not in pred:
                continue
            record, score = grade(dict(**meta, partition=part), gold, pred[rid])
            record.update(engine=pred[rid].get("engine","batched"), batch_size=pred[rid].get("batch_size",""),
                          batch_seed=pred[rid].get("batch_seed",""))
            if test:
                check(dict(id=rid, **score) == oldscores[rid], f"Historical strict score mismatch: {rid}")
            records.append(record)
            scores.append(score)
        if test:
            original = read(OLD / "scores/summary.json")
            check(len(records) == 200 and aggregate(scores)["metrics"] == original["metrics"],
                  "Historical aggregate differs")
            audit["historical_recheck"] = dict(all_200_scores_equal=True, all_micro_metrics_equal=True,
                                               historical_scores_sha256=PREV_SCORES)
    audit["scored"] = len(records)
    return records, scores

def summarize(records, scores, progress):
    # Reuse the frozen passage-bootstrap procedure with the same seed per block.
    # This exactly reproduces the original 200-document intervals in the final run.
    prior_reps = previous.REPS
    reps = 500 if progress else prior_reps
    partitions = list(dict.fromkeys(r["partition"] for r in records))
    wide, long = [], []
    blocks = {}
    previous.REPS = reps
    try:
        for label in ["all", *partitions, "supplemental"]:
            ids = tuple(i for i, r in enumerate(records)
                        if label == "all" or label in (r["partition"], r["split"]))
            if not ids:
                continue
            if ids not in blocks:
                blocks[ids] = previous.summarize([records[i] for i in ids], [scores[i] for i in ids])
            groups, metrics = blocks[ids]
            if label == "generalization" and not progress:
                ref = read(OLD / "scores/summary.json")
                check(groups[0] == ref["overall"], "Original 200-run aggregate/CI mismatch")
            dims = ([""] if label == "all" else
                    ["partition", "split"] if label == "generalization" else
                    ["split"] if label == "supplemental" else ["partition"])
            for prefix in dims:
                def copy(row):
                    result = dict(row)
                    if prefix:
                        sub = row["dimension"]
                        result.update(dimension=prefix if sub == "overall" else f"{prefix}_{sub}",
                                      group=label if sub == "overall" else f"{label}|{row['group']}")
                    result.update(scope=label, category=row["group"], provisional=int(progress))
                    return result
                wide.extend(copy(g) for g in groups)
                long.extend(copy(m) for m in metrics)
    finally:
        previous.REPS = prior_reps
    lookup = {(m["dimension"], m["group"], m["metric"]): m for m in long}
    check(len(lookup) == len(long), "Duplicate group key")
    for g in wide:
        m = lookup[g["dimension"], g["group"], "overall"]
        for f in ("tp", "predicted", "gold", "precision", "recall"):
            g["overall_" + f] = m[f] if m.get(f + "_defined", True) else None
        g["nonempty"] = g["n"] - g["gold_empty"]
        g["nonempty_valid_empty_rate"] = previous.ratio(g["nonempty_missed"], g["nonempty"])
    for dim in ("partition", "split", "genre", "source_code", "partition_genre", "split_genre",
                "text_length", "long_chain", "empty"):
        group_rows = [g for g in wide if g["dimension"] == dim]
        for field in ("n", "json_valid", "overall_tp", "overall_predicted", "overall_gold",
                      "ref_nodes", "ref_edges", "nonempty_missed", "empty_false_positive", "invalid"):
            check(sum(g[field] for g in group_rows) == wide[0][field], f"Group reconciliation failed: {dim} {field}")
    return wide, long, reps


def coverage(records, manifest, audit):
    totals = Counter()
    for key in ("generalization_by_group", "supplemental_by_group"):
        totals.update({k: v["records"] for k, v in manifest[key].items()})
    groups = audit["reference_counts"]["all"]["genres"]
    entries = []
    for genre, n in totals.items():
        done = Counter(r["partition"] for r in records if r["genre"] == genre)
        available = groups.get(genre, {}).get("records", 0)
        entries.append(dict(genre=genre, expected=n, references_available=available, scored=done.total(),
                            generalization=done["generalization"], public=done["public"],
                            restricted=done["restricted"], missing_references=n-available,
                            pending_predictions=available-done.total(), coverage=done.total()/n))
    check(sum(r["expected"] for r in entries) == 1050 and sum(r["scored"] for r in entries) == len(records),
          "Coverage does not reconcile")
    return entries


def publish(out, audit, records, scores, manifest, progress):
    wide, long, reps = summarize(records, scores, progress)
    status = ("progress" if progress else "full" if len(records)==1050 else "public_only")
    counted = Counter(r["partition"] for r in records)
    part = {k: dict(expected=n, scored=counted[k], missing=n-counted[k]) for k, n in PARTS.items()}
    cov = coverage(records, manifest, audit)
    report = dict(status=status, provisional=progress, scored=len(records), declared=1050,
                  remaining=1050-len(records), restricted_missing=part["restricted"]["missing"],
                  partition_coverage=part, genre_coverage=cov,
                  overall=wide[0], metrics=aggregate(scores)["metrics"],
                  annotation_status=audit["reference_status"],
                  aggregation="Strict adjacent micro F1. Each ID counted once. Invalid output contributes no prediction facts.",
                  uncertainty=dict(level=.95, method="Within-group passage percentile bootstrap, F1 only",
                                   replicates=reps, seed=previous.SEED,
                                   caveat="No CI if reference support is zero. No uncertainty for source or sampling seed."),
                  group_rules=dict(scope="all, generalization, public, restricted (if available) or supplemental",
                                   partition="generalization vs public vs restricted; split=generalization vs supplemental",
                                   category="The group within a scope, with all for scope totals",
                                   text_length="Fixed original threshold. short <=311 words, long >=312",
                                   long_chain="5plus if any reference chain has at least five nodes",
                                   empty="No reference chains. Valid empty and invalid predictions kept separate."),
                  diagnostics=dict(empty_false_positive_rate="valid nonempty predictions / all empty references",
                                   nonempty_miss_rate="valid empty or invalid / all nonempty references",
                                   nonempty_valid_empty_rate="valid empty / all nonempty references",
                                   graph_issue="Any structural warning except alias matching",
                                   invalid_ids=[r["id"] for r in records if not r["json_valid"]],
                                   hit_limit_ids=[r["id"] for r in records if r["hit_token_limit"]],
                                   empty_false_positive_ids=[r["id"] for r in records if r["empty_false_positive"]]))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "audit.json", dict(**audit, status=status))
    save_csv(out / "coverage.csv", cov)
    save_csv(out / "groups.csv", wide)
    save_csv(out / "metrics.csv", long)
    with (out / "scores.jsonl").open("w", encoding="utf8") as handle:
        for r, s in zip(records, scores, strict=True):
            handle.write(json.dumps(dict(id=r["id"], **s), ensure_ascii=False, allow_nan=False) + "\n")
    save_csv(out / "per_item.csv",
             [{**r, **{m + "_" + field: val for m, v in s["metrics"].items() for field, val in v.items()}}
              for r, s in zip(records, scores, strict=True)])
    save(out / "summary.json", report)
    print(f"status={status} scored={len(records)}/1050 restricted={counted['restricted']}/335 output={out}")
    for g in wide:
        if g["dimension"] in ("overall", "partition", "genre") or (g["dimension"],g["group"]) == ("split","supplemental"):
            print(g["dimension"],g["group"],g["n"],f"F1={g['overall_f1']:.4f}",f"valid={g['json_valid']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--progress", action="store_true", help="Allow partial supplemental predictions")
    modes.add_argument("--audit-only", action="store_true", help="Verify inputs and the original 200 only")
    parser.add_argument("--require-full", action="store_true", help="Require all 1,050 references and predictions")
    parser.add_argument("--out", type=Path, help="Separate output directory")
    args = parser.parse_args()
    if args.progress and args.require_full:
        parser.error("--progress cannot be used with --require-full")
    default = "scores_progress" if args.progress else "scores"
    out = (args.out or ROOT / default).resolve()
    check(not out.is_relative_to(OLD) and not out.is_relative_to(DATA), "Use a separate output directory")
    if args.progress:
        check(out != (ROOT / "scores").resolve() and
              (not (out/"summary.json").is_file() or read(out/"summary.json").get("provisional")),
              "Progress output must be separate from final results")
    examples, audit, manifest, limit = audit_sources(args.progress or args.audit_only, args.require_full)
    records, scores = evaluate(examples, audit, limit, progress=args.progress, audit_only=args.audit_only)
    if args.audit_only:
        out.mkdir(parents=True, exist_ok=True)
        save(out / "input_audit.json", audit)
        print("Verified",audit["checked_reference_count"],"references and reproduced 200 historical scores")
        return
    if not args.progress:
        check(len(records) == audit["checked_reference_count"] and len(records) in (715, 1050),
              "Final run requires all available predictions")
    publish(out, audit, records, scores, manifest, args.progress)


if __name__ == "__main__":
    main()
