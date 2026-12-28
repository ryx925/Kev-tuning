"""Directed adjacent activity transitions. Sequence numbers are local references only."""
from collections import Counter, defaultdict
from copy import deepcopy
import re
import unicodedata

from trip_chain.data.adjacent import validate_adjacent_gold
from trip_chain.data.grpo import strict_json, validate_shape
from trip_chain.evaluation.chain_f1 import prf
from trip_chain.training.grpo_rewards import (
    assignment, facts, node_similarity, norm, person_similarity,
)


def person_key(name):
    name = norm(unicodedata.normalize("NFKC", name)).replace("’", "'")
    # Do not erase plural markers or conflate speaker and listener.
    name = re.sub(r"^(?:the|an|a) +", "", name)
    if name in {"narrator", "diarist", "i", "myself", "first-person narrator"}:
        return "i", ""
    name = re.sub(r"^(mr|mrs|ms|miss|dr|prof|rev|sir|lady|lord|capt|general)\. +", r"\1 ", name)
    title, _, body = name.partition(" ")
    if body and title in {"mr", "mrs", "ms", "miss", "dr", "prof", "rev", "sir",
                           "lady", "lord", "capt", "general"}:
        return body, title
    return name, ""


def person_map(pred, gold, aliases):
    # Freeze exact one-to-one assignments, including ties resolved by occupation.
    paired = assignment([[person_similarity(p, g) for g in gold] for p in pred])
    additions = {}
    if not aliases:
        return paired, additions
    pp, gg = [[person_key(x["person"]["person_name"]) for x in chains] for chains in (pred, gold)]
    pc, gc = Counter(x for x, t in pp), Counter(x for x, t in gg)
    available = {x: (j, title) for j, (x, title) in enumerate(gg) if j not in paired.values()}
    for i, (name, title) in enumerate(pp):
        if i in paired or name not in available or pc[name] != 1 or gc[name] != 1:
            continue
        j, other = available[name]
        if title != other:
            # In historical sources a married name or a peerage often denotes a
            # different person. Do not resolve those without external evidence.
            if (title and other) or (title or other) in {"mrs", "lord", "lady"}:
                continue
        additions[i] = j
    return {**paired, **additions}, additions


def validate_prediction(obj):
    # Check schema without using the gold convention 1..n to interpret local IDs.
    # The real labels below never change. This copy only checks field shapes.
    probe = deepcopy(obj)
    for chain in probe["chains"]:
        for node in chain["nodes"]:
            if type(node["sequence"]) is int:
                node["sequence"] = 1
        for edge in chain["edges"]:
            for k in ("from_sequence", "to_sequence"):
                if type(edge[k]) is int:
                    edge[k] = 1
    validate_shape(probe)
    for c in obj["chains"]:
        if not c["person"]["person_name"] or not c["nodes"]:
            raise ValueError("Each participant needs a name and at least one activity")
        if any(not x["activity_name"] for x in c["nodes"]):
            raise ValueError("Missing activity name")
        if any("evidence" in x for x in c["nodes"] + c["edges"]):
            raise ValueError("Unexpected evidence in SFT prediction")


def node_map(pred, gold):
    """Prioritize the number of name matches before place/time tie-breaks."""
    bonus = 1 + 9 * min(len(pred), len(gold))
    weights = [[node_similarity(p, g) +
                bonus * (norm(p["activity_name"]) == norm(g["activity_name"]))
                for g in gold] for p in pred]
    return {i: ("g", j) for i, j in assignment(weights).items()}


def local_edges(chains, owners, diagnostics):
    """Resolve each local ID once. Broken or repeated edges remain in FP counts."""
    by_name = defaultdict(list)
    unscoped = Counter()
    for ci, chain in enumerate(chains):
        owner = owners.get(ci, ("p", ci))
        seq = [n["sequence"] for n in chain["nodes"]]
        counts = Counter(seq)
        names = {n["sequence"]: norm(n["activity_name"]) for n in chain["nodes"]}
        positions = {v: i for i, v in enumerate(seq)}
        diagnostics["noncanonical_chains"] += int(seq != list(range(1, len(seq) + 1)))
        diagnostics["duplicate_ids"] += sum(v - 1 for v in counts.values())
        seen = set()
        for ei, edge in enumerate(chain["edges"]):
            x, y = edge["from_sequence"], edge["to_sequence"]
            if counts[x] != 1 or counts[y] != 1 or x == y or (x, y) in seen:
                diagnostics["invalid_edge_references"] += 1
                # Gold has no invalid identities. A bad prediction cannot hit any gold.
                pair = (("invalid", ci, ei), None)
            else:
                pair = names[x], names[y]
                # For A -> A there is no direction signal in the names. Use the
                # chronological list order just for this tie, never numeric ID order.
                if names[x] == names[y] and positions[x] > positions[y]:
                    pair = (("reverse", ci, ei), None)
                    diagnostics["reversed_identical_names"] += 1
            seen.add((x, y))
            unscoped[pair] += 1
            by_name[(owner, *pair)].append(edge)
        diagnostics["adjacency_errors"] += int(
            len(counts) != len(seq) or seen != set(zip(seq, seq[1:])) or
            len(seen) != len(chain["edges"]))
    return by_name, unscoped


ATTRS = ("travel_mode", "travel_duration")


def attribute_hits(p, g):
    return sum(p[k] is not None and norm(p[k]) == norm(g[k]) for k in ATTRS)


def edge_facts(pred, gold, paired, diagnostics):
    """One directed link per occurrence. Attributes cannot combine two different trips."""
    p, pu = local_edges(pred, {i: ("g", j) for i, j in paired.items()}, diagnostics)
    g, gu = local_edges(gold, {i: ("g", i) for i in range(len(gold))}, Counter())
    a, b = Counter(), Counter()

    def count(dest, identity, edge):
        dest[("edge", identity)] += 1
        for k in ATTRS:
            if edge[k] is not None:
                dest[(k, identity, norm(edge[k]))] += 1

    for key in p.keys() | g.keys():
        ps, gs = p.get(key, []), g.get(key, [])
        if len(ps) == len(gs) == 1:
            m = {0: 0}
        else:
            m = assignment([[1 + attribute_hits(x, y) for y in gs] for x in ps])
        for j, edge in enumerate(gs):
            count(b, (key, j), edge)
        for i, edge in enumerate(ps):
            count(a, (key, m.get(i, ("extra", i))), edge)
    return (a, pu), (b, gu)


def select(counter, kind):
    return Counter({k: n for k, n in counter.items() if k[0] == kind})


def categories(f, trips, chains):
    edges, unscoped = trips
    person = select(f["node"], "person_field")
    activity = select(f["node"], "node_field")
    names = Counter({k: v for k, v in activity.items() if k[3] == "activity_name"})
    base_time = select(f["time"], "node_time")
    links = select(edges, "edge")
    modes = select(edges, "travel_mode")
    durations = select(edges, "travel_duration")
    content = person + activity + base_time + modes + durations
    # The unscoped diagnostics deliberately remove owner gating. Never add these
    # duplicates to overall F1 or use them for checkpoint selection.
    return dict(person=person, activity=activity, travel=links + modes,
                time=base_time + durations, chain_order=f["chain"], overall=content + links,
                content=content, edge_only=links, travel_mode=modes, travel_duration=durations,
                travel_info=modes + durations, activity_name=names, edge_unscoped=unscoped,
                activity_name_unscoped=Counter(norm(x["activity_name"]) for c in chains for x in c["nodes"]))


def compare_adjacent(raw, gold, *, aliases=True):
    validate_adjacent_gold(gold)
    try:
        pred = strict_json(raw)
        validate_prediction(pred)
        valid = True
    except (ValueError, TypeError, KeyError, RecursionError, IndexError):
        pred, valid = {"chains": []}, False
    pc, gc = pred["chains"], gold["chains"]
    paired, additions = person_map(pc, gc, aliases)
    aligned = deepcopy(pc)
    mapping = {}
    for i, c in enumerate(pc):
        if i not in paired:
            mapping[i] = (("p", i), {})
            continue
        j = paired[i]
        if i in additions:
            aligned[i]["person"]["person_name"] = gc[j]["person"]["person_name"]
        mapping[i] = (("g", j), node_map(c["nodes"], gc[j]["nodes"]))
    diagnostics = Counter(noncanonical_chains=0, duplicate_ids=0, invalid_edge_references=0,
                          adjacency_errors=0, reversed_identical_names=0, aliases=len(additions))
    pe, ge = edge_facts(pc, gc, paired, diagnostics)
    a = categories(facts(aligned, mapping), pe, pc)
    b = categories(facts(gc), ge, gc)
    metrics = {k: prf((a[k] & b[k]).total(), a[k].total(), b[k].total()) for k in a}
    return dict(json_valid=valid, metrics=metrics, exact_match=valid and pred == gold,
                graph_diagnostics=dict(diagnostics))
