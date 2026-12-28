"""Replay fixed SFT test outputs. No decoding, re-alignment or threshold tuning.

Run with RYX/RL-test/.venv/Scripts/python.exe replay.py. The candidate file
must contain all and only the nonliteral matches (within its test partition)
from the frozen adjacent scorer. Only the listed decision keys may gain TP.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "RL-test/sft/code/src"
DATA = ROOT / "RL-test/datasets/activity_chains_refined_20261217"
RUN = ROOT / "outputs/sft_refined_4b_B_2173ed7"
sys.path.insert(0, str(SRC))
from trip_chain.evaluation import adjacent as adj
from trip_chain.evaluation.chain_f1 import prf


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    return [adj.strict_json(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def alignment(pc, gc):
    """Return immutable decisions in original, zero-based array coordinates."""
    people = adj.person_map(pc, gc, aliases=True)[0]
    literal, other = set(), {}
    for pi, gi in people.items():
        pn, gn = pc[pi]["nodes"], gc[gi]["nodes"]
        for i, (_, j) in adj.node_map(pn, gn).items():
            p, g = pn[i]["activity_name"], gn[j]["activity_name"]
            if adj.norm(p) == adj.norm(g):
                literal.add((pi, gi, i, j))
            else:
                other[pi, gi, i, j] = p, g
    return people, literal, other


def instance_hits(pc, gc, people, correct):
    """Match by owner and directed endpoint instances, using IDs only locally.

    Invalid, repeated and unpaired predictions stay in the original denominators.
    A repeated prediction cannot supply attributes to another occurrence.
    """
    matched = {(pi, i): j for pi, gi, i, j in correct if people.get(pi) == gi}
    hits = {}
    for pi, gi in people.items():
        pred, gold = pc[pi], gc[gi]
        ids = [n["sequence"] for n in pred["nodes"]]
        counts = Counter(ids)
        unique = {x: i for i, x in enumerate(ids) if counts[x] == 1}
        gold_ids = {n["sequence"]: j for j, n in enumerate(gold["nodes"])}
        expected = {(gold_ids[e["from_sequence"]], gold_ids[e["to_sequence"]]): (k, e)
                    for k, e in enumerate(gold["edges"])}
        seen = set()
        for k, edge in enumerate(pred["edges"]):
            a, b = edge["from_sequence"], edge["to_sequence"]
            if a not in unique or b not in unique or a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            i, t = unique[a], unique[b]
            if i > t and adj.norm(pred["nodes"][i]["activity_name"]) == adj.norm(
                    pred["nodes"][t]["activity_name"]):
                continue  # Retain the original reversal guard for equal names.
            pair = matched.get((pi, i)), matched.get((pi, t))
            if pair in expected:
                gk, gold_edge = expected.pop(pair)
                hits[pi, k, gi, gk] = adj.attribute_hits(edge, gold_edge)
    return hits


def revise(metrics, extra_names, hits):
    """Replace the three disjoint numerator components. Freeze all denominators."""
    counts = {k: metrics[k]["tp"] for k in ("activity_name", "edge_only", "travel_info", "overall")}
    counts["activity_name"] += extra_names
    if hits is not None:
        counts["edge_only"] = len(hits)
        counts["travel_info"] = sum(hits.values())
    counts["overall_fixed_attrs"] = (counts["overall"] + extra_names
                                      + counts["edge_only"] - metrics["edge_only"]["tp"])
    counts["overall"] = counts["overall_fixed_attrs"] + counts["travel_info"] - metrics["travel_info"]["tp"]
    out = {}
    for k, tp in counts.items():
        old = metrics["overall" if k == "overall_fixed_attrs" else k]
        require(0 <= tp <= min(old["predicted"], old["gold"]), f"Inconsistent {k} TP")
        out[k] = prf(tp, old["predicted"], old["gold"])
    return out


def regression():
    def chain(names):
        return dict(person=dict(person_name="Amy", identity_occupation=None),
                    nodes=[dict(sequence=i, activity_name=n, activity_place=f"site {i}",
                                activity_start_time=None, activity_duration=None)
                           for i, n in enumerate(names, 1)],
                    edges=[dict(from_sequence=i, to_sequence=i + 1, travel_mode="walk",
                                travel_duration=None) for i in range(1, len(names))])

    def check(case, pred, gold, wanted, accept=False):
        pc, gc = [pred], [gold]
        score = adj.compare_adjacent(json.dumps({"chains": pc}), {"chains": gc})
        require(score["json_valid"], case + " malformed fixture")
        people, literal, other = alignment(pc, gc)
        hits = instance_hits(pc, gc, people, literal | set(other) if accept else literal)
        results = revise(score["metrics"], len(other) if accept else 0, hits)
        actual = (results["activity_name"]["tp"], len(hits), results["edge_only"]["predicted"],
                  results["travel_info"]["tp"])
        require(actual == wanted, f"{case}: {actual} != {wanted}")

    g = chain("ABC")
    p = chain("AXC")
    check("unapproved", p, g, (2, 0, 2, 0))
    check("middle rewrite", p, g, (3, 2, 2, 2), True)
    p["edges"][0]["travel_mode"] = "train"
    check("independent attributes", p, g, (3, 2, 2, 1), True)
    p["edges"].append(deepcopy(g["edges"][0]))
    check("duplicate cannot repair mode", p, g, (3, 2, 3, 1), True)
    p = chain("AXC")
    p["edges"][0].update(from_sequence=2, to_sequence=1)
    check("reversed", p, g, (3, 1, 2, 1), True)
    p["person"]["person_name"] = "Ben"
    check("wrong person", p, g, (0, 0, 2, 0), True)
    p = chain("ABC")
    p["nodes"][2]["sequence"] = 2
    check("ambiguous IDs", p, g, (3, 0, 2, 0))
    p = chain("ABC")
    p["nodes"][1]["sequence"] = 17
    p["edges"][0]["to_sequence"] = p["edges"][1]["from_sequence"] = 17
    check("renumbered", p, g, (3, 2, 2, 2))
    g = chain("ABAB")
    check("repeated occurrences", deepcopy(g), g, (4, 3, 3, 3))
    p = deepcopy(g)
    p["edges"][0]["to_sequence"] = 4
    check("same name, wrong occurrence", p, g, (4, 2, 3, 2))
    p = chain("AA")
    p["edges"][0].update(from_sequence=2, to_sequence=1)
    check("reversed identical names", p, chain("AA"), (2, 0, 1, 0))


def load_inputs(candidates, decisions):
    config = adj.strict_json((RUN / "evaluations/test/epoch-3/config.json").read_text(encoding="utf8"))
    test = RUN / "raw_test_epoch3/temperature_0.7.jsonl"
    for path, expected in ((test, "d4a4363dd43b5ca5ab1540b3f31da6b1c6093982ab35b7ed4eb890f5e5118cfd"),
                           (DATA / "test.jsonl", config["test_sha256"]),
                           (DATA / "index.csv", config["index_sha256"])):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Version changed: {path}")
    with (DATA / "index.csv").open(encoding="utf-8-sig") as f:
        index = {r["id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    predictions = rows(test)
    require(len(predictions) == len(index) == len({r["id"] for r in predictions}) == 261, "Test size")
    for r, g in zip(predictions, rows(DATA / "test.jsonl"), strict=True):
        require(r["id"] == g["id"] and r["gold"] == {"chains": g["chains"]}, "Test alignment")
    table, keys = defaultdict(dict), set()
    for r in rows(candidates):
        if r["split"] != "test":
            continue
        rid, key = r["id"], r["key"]
        coord = r["pi"], r["gi"], r["i"], r["j"]
        require(r["source"] == index[rid]["source"], f"Wrong source: {rid}")
        require(key not in keys and coord not in table[rid], f"Duplicate candidate: {key}")
        keys.add(key)
        table[rid][coord] = r
    methods = adj.strict_json(decisions.read_text(encoding="utf-8-sig"))
    require(isinstance(methods, dict) and methods and "baseline" not in methods, "Expected named methods")
    for label, accepted in methods.items():
        require(isinstance(accepted, list) and len(set(accepted)) == len(accepted)
                and set(accepted) <= keys, f"Duplicate/unknown test decision in {label}")
    return index, predictions, table, {m: set(v) for m, v in methods.items()}


def replay(candidates, decisions, out):
    index, predictions, table, methods = load_inputs(candidates, decisions)
    detailed, totals = [], defaultdict(Counter)
    for r in predictions:
        rid = r["id"]
        source = index[rid]["source"]
        score = adj.compare_adjacent(r["raw_output"], r["gold"])
        require(score == r["scores"], f"Strict scorer differs: {rid}")
        pc = adj.strict_json(r["raw_output"])["chains"] if score["json_valid"] else []
        gc, metrics = r["gold"]["chains"], score["metrics"]
        people, literal, other = alignment(pc, gc)
        require(len(literal) == metrics["activity_name"]["tp"], f"Literal TP mismatch: {rid}")
        require(set(other) == set(table[rid]), f"Nonliteral candidate coverage differs: {rid}")
        for coord, (p, g) in other.items():
            c = table[rid][coord]
            require((adj.norm(p), adj.norm(g)) == (adj.norm(c["p"]), adj.norm(c["g"])),
                    f"Name mismatch: {c['key']}")
        literal_hits = instance_hits(pc, gc, people, literal)
        baseline = revise(metrics, 0, None)
        variants = [("baseline", "strict", [], baseline, None),
                    ("baseline", "strict_instance", [], revise(metrics, 0, literal_hits), literal_hits)]
        for label, keys in methods.items():
            accepted = {coord: c["key"] for coord, c in table[rid].items() if c["key"] in keys}
            hits = instance_hits(pc, gc, people, literal | set(accepted))
            variants.extend([(label, "name_only", list(accepted.values()), revise(metrics, len(accepted), None), None),
                             (label, "name_instance", list(accepted.values()),
                              revise(metrics, len(accepted), hits), hits)])
        for label, variant, accepted, updated, hits in variants:
            row = dict(id=rid, source=source, split_group=index[rid]["split_group"], method=label,
                       variant=variant, valid=int(score["json_valid"]), candidates=len(other),
                       accepted_keys=json.dumps(accepted, ensure_ascii=False),
                       instance_edges=json.dumps([list(k) + [v] for k, v in hits.items()]) if hits is not None else "")
            for metric, values in updated.items():
                for field in ("tp", "predicted", "gold"):
                    row[f"{metric}_{field}"] = values[field]
                row[f"{metric}_delta_tp"] = values["tp"] - baseline[metric]["tp"]
                for part in ("all", source):
                    dest = totals[label, variant, part, metric]
                    dest.update(samples=1, valid=row["valid"], candidates=len(other), accepted=len(accepted),
                                tp=values["tp"], predicted=values["predicted"], gold=values["gold"],
                                delta_tp=row[f"{metric}_delta_tp"])
            detailed.append(row)
    summary = []
    for (label, variant, source, metric), counts in totals.items():
        record = dict(method=label, variant=variant, source=source, metric=metric, **counts)
        record.update(prf(counts["tp"], counts["predicted"], counts["gold"]))
        base = totals["baseline", "strict", source, metric]
        record["delta_f1_pp"] = 100 * (record["f1"] - prf(base["tp"], base["predicted"], base["gold"])["f1"])
        summary.append(record)
        if source == "all" and metric == "overall":
            print(label, variant, "overall F1 %.4f%%" % (100 * record["f1"]), "TP delta", counts["delta_tp"])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "replay.csv", summary)
    write_csv(out / "replay_rows.csv", detailed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=HERE / "data/real.jsonl")
    parser.add_argument("--decisions", type=Path, default=HERE / "decisions.json")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    regression()
    print("11 replay regression checks passed")
    if not args.self_test:
        replay(args.candidates, args.decisions, args.out)
