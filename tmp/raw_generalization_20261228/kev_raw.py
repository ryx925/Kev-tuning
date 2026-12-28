"""Extract public Kev/NLI evidence from the RYX workspace, with CPU-only consistency checks."""
from pathlib import Path
import csv
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from bisect import bisect_left, bisect_right

ROOT = Path.cwd() / "outputs"
OUT = ROOT / "raw_generalization_20261228" / "03_Kev_NLI"
NEXT, SOLO, V2 = "kev_next", "kev_solo", "kev_v2"
EIGHT, CAL, HEAD = "kev_next/E8", "kev_next/calibration", "kev_solo/head"
SPLITS = {"external": 169, "public": 672}
PARTS = dict(原泛化测试="external", 公开补充="public", 公开合并="all_cross")
BUDGET = dict(常规="main", 严格="tight", 中间="mid")
assert __debug__, "Run without -O to enable verification"
assert ROOT.is_dir()


def read_json(path):
    return json.loads((ROOT / path).read_bytes())


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def lines(path):
    with (ROOT / path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def unique(records, field="key"):
    out = {}
    for record in records:
        k = record[field]
        assert k not in out, k
        out[k] = record
    return out


def csv_out(name, data):
    dest = OUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    assert list(rows(dest)) == [{k: str(v) for k, v in row.items()} for row in data], name


def public_rows(path):
    selected = [r for r in rows(path) if r["split"] in SPLITS]
    assert Counter(r["split"] for r in selected) == SPLITS, path
    return unique(selected)


pairs = public_rows("kev_next/all_details.csv")
keys = set(pairs)
assert len(keys) == 841
assert len(next(iter(pairs.values()))) == 198
assert Counter(r["vote"] for r in pairs.values()) == dict(Y=342, N=220, D=53, U=3, X=223)
assert len({r["id"] for r in pairs.values()}) == 350
assert len({r["id"] for r in pairs.values() if r["vote"] in {"Y", "N"}}) == 286
documents = unique(rows("cross_all/scores/per_item.csv"), "id")
assert Counter(v["partition"] for v in documents.values()) == {"generalization": 200, "public": 515}
by_id = defaultdict(list)
for split, source, ballots, prefix, ref_path, pred_path in [
    ("external", "external", "vote", "ext", "sft_cross_genre/input/generalization/test.jsonl",
     "sft_cross_genre/predictions.jsonl"),
    ("public", "public_pairs", "public", "pub", "cross_all/input/supplemental/public_515.jsonl",
     "cross_all/pred_public.jsonl"),
]:
    refs, preds = (unique(lines(f), "id") for f in (ref_path, pred_path))
    partition = "generalization" if split == "external" else "public"
    assert set(refs) == set(preds) == {k for k, v in documents.items() if v["partition"] == partition}
    coords = unique(lines(f"kev_v2/{source}.jsonl"))
    assert set(coords) == {k for k, v in pairs.items() if v["split"] == split}
    votes = {side: unique(rows(f"kev_v2/{ballots}_{side}.csv"), "no") for side in "ab"}
    assert set(votes["a"]) == set(votes["b"]) == {str(i + 1) for i in range(SPLITS[split])}
    for k, info in coords.items():
        p = pairs[k]
        assert all(p[x] == str(value) for x, value in info.items() if x in p)
        doc = info["id"]
        assert p["group"] == doc
        assert (p["book"], p["source"]) == (documents[doc]["genre"], documents[doc]["source_code"])
        p.update({field: str(info[field]) for field in ("pi", "gi", "i", "j")})
        assert k == "/".join([prefix, doc, p["pi"], p["gi"], p["i"], p["j"]])
        assert all(info[f] >= 0 for f in ("pi", "gi", "i", "j"))
        ref = refs[doc]["chains"][info["gi"]]
        pred = json.loads(preds[doc]["raw_output"])["chains"][info["pi"]]
        assert ref["person"]["person_name"] == info["actor"]
        assert pred["nodes"][info["i"]]["activity_name"].strip() == p["p"]
        assert ref["nodes"][info["j"]]["activity_name"].strip() == p["g"]
        assert p["g"] != p["p"]
        p.update(partition=partition, pred_actor=pred["person"]["person_name"])
        for side, vote in votes.items():
            v = vote[p["no"]]
            assert v["vote"] == p[side]
            assert v.get("reason", "") == p["reason_" + side]
            assert bool(p["reason_" + side]) == (split == "external")
        assert p["vote"] == (p["a"] if p["a"] == p["b"] else "D")
        by_id[doc].append(p)
    print(split, len(coords), "activities checked against", len(refs), "documents")


def extract_requests(*paths, dest=None):
    original = {}
    for path in paths:
        with (ROOT / path).open("rb") as f:
            for line in f:
                if not line.startswith((b'{"key": "ext/', b'{"key": "pub/')):
                    continue
                k = json.loads(line)["key"]
                assert k in keys and k not in original, k
                original[k] = line.rstrip(b"\r\n") + b"\n"
    assert set(original) == keys
    if dest:
        out = OUT / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"".join(original[k] for k in pairs))
        assert unique(lines(out)) == {k: json.loads(line) for k, line in original.items()}
    return {k: json.loads(line) for k, line in original.items()}


current = extract_requests("kev_next/test_inputs.jsonl", dest="requests_841.jsonl")
assert current == extract_requests("kev_v2/v2_eval.jsonl", "kev_v2/public_new.jsonl")
assert current == extract_requests("kev_solo/test_inputs.jsonl")
earlier = extract_requests("kev_v2/pilot_ext.jsonl", "kev_v2/public_old.jsonl",
                           dest="requests_kev1_841.jsonl")
for k, p in pairs.items():
    for source, limit in [(current, 196), (earlier, 115)]:
        req = source[k]["request"]
        state = req["state"]
        assert [state[x] for x in ["actor", "reference_activity", "candidate_activity"]] == [p["actor"], p["g"], p["p"]]
        assert "label" not in req["questions"]["accept"]
        assert len(state["passage"].split()) <= limit
    p["q_actor"] = earlier[k]["q_actor"]


def merge(path):
    selected = public_rows(path)
    assert set(selected) == keys
    for k, rec in selected.items():
        p = pairs[k]
        for field, value in rec.items():
            assert p.get(field, value) == value, (path, k, field)
            p[field] = value


for f in ["kev_next/details.csv", "kev_next/E8/details.csv", "kev_solo/details.csv",
          "kev_solo/head/all_scores.csv", "kev_v2/details.csv", "kev_v2/sensitivity_rows.csv"]:
    merge(f)


@lru_cache(None)
def vector(*paths):
    out = {}
    for path in paths:
        for k, v in read_json(path).items():
            if k.startswith(("pub/", "ext/")):
                assert k in keys and k not in out, (path, k)
                out[k] = v
    assert set(out) == keys, paths
    return out


nli = vector("kev_v2/ext_nli.json", "kev_v2/pub_nli.json")
qwen = vector("kev_v2/ext_qwen.json", "kev_v2/pub_qwen.json")
kev1 = vector("kev_v2/ext_kev.json", "kev_v2/pub_kev.json")
fresh = {i: vector(f"kev_v2/run/e{i}.json", f"kev_v2/pub_e{i}.json") for i in [1, 2]}
for k, p in pairs.items():
    p["nli_ab"], p["nli_ba"] = map(str, nli[k])
    p["qwen_ab"], p["qwen_ba"] = map(str, qwen[k])
    assert all(0 <= x <= 1 for x in [*nli[k], *qwen[k], kev1[k]])


def locked_scores(method, step):
    if method == "nli":
        return {k: a for k, (a, b) in nli.items()}, "kev_v2/{ext,pub}_nli.json"
    if method in ("old", "v2"):
        return fresh[step], f"kev_v2/run/e{step}.json + kev_v2/pub_e{step}.json"
    if method == "E0":
        method = "hard"
    base = (f"kev_solo/{method}" if method in ("hard", "loss", "layers", "head")
            else "kev_next/E1" if method == "E1" else f"kev_next/runs/{method}")
    source = f"{base}/full{step}.json"
    return vector(source), source


catalog = {}
verified = Counter()


def register(stage, budget, name, col, step, threshold, scores, source, add=False):
    # Existing score strings are retained verbatim. Add missed operating points only from frozen parameters.
    sc, th, ac = [col + suffix for suffix in ("_score", "_threshold", "_accept")]
    assert (stage, budget, name) not in catalog
    t = float(threshold)
    for k, p in pairs.items():
        value = scores[k]
        if add:
            assert not {sc, th, ac}.intersection(p)
            p.update({sc: str(value), th: str(threshold), ac: str(int(value >= t))})
        assert float(p[th]) == t, (stage, k, th)
        compare = math.isclose(float(p[sc]), value, rel_tol=0, abs_tol=1e-13) if stage == V2 else float(p[sc]) == value
        assert compare and math.isfinite(value), (stage, k, sc, p[sc], value)
        assert int(p[ac]) == (value >= t) == (float(p[sc]) >= float(p[th])), (stage, k, ac)
    catalog[stage, budget, name] = dict(experiment=stage, policy=budget, method=name,
        step_or_epoch=step, score_field=sc, threshold_field=th, accept_field=ac, threshold=threshold,
        value_origin="按原始分数及固定阈值补列" if add else "原逐对明细", score_source=source)


base = read_json("kev_next/locked.json")
for stage, plans in [(NEXT, base), (SOLO, read_json("kev_solo/locked.json")),
                     (HEAD, {b: {"records": {"head": r}} for b, r in read_json("kev_solo/head/locked.json").items()})]:
    for b, lock in plans.items():
        for m, spec in lock["records"].items():
            step = spec.get("step", spec.get("epoch"))
            col = m if b == "main" else m + "_" + b
            register(stage, b, m, col, step, spec["threshold"], *locked_scores(m, step))
for m, spec in read_json("kev_next/E8/locked.json").items():
    for rule in ("ordinary", "midpoint"):
        new = m.startswith("E8") == (rule == "ordinary")
        col = m + "_" + rule if new else m
        register(EIGHT, rule, m, col, spec["step"], spec[rule]["threshold"],
                 *locked_scores(m, spec["step"]), add=new)
cuts = read_json("kev_next/calibration/cut.json")
for m in ("nli", "E0", "E3_10"):
    s = base["main"]["records"][m]
    cut = cuts[m]["cut"] if m in cuts else s["threshold"]
    register(CAL, "cal", m, m + "_cal" if m in cuts else m, s["step"], cut, *locked_scores(m, s["step"]))
for preset, col in (("main", "E3_10"), ("tight", "E2_tight"), ("mid", "E3_10_mid"), ("E8", "E8")):
    cli = extract_requests(f"kev_next/cli_{preset}.jsonl", dest=f"cli/cli_{preset}.jsonl")
    for k, rec in cli.items():
        p = pairs[k]
        assert rec["preset"] == preset and rec["accept"] == bool(int(p[col + "_accept"]))
        assert rec["score"] == float(p[col + "_score"]) and rec["threshold"] == float(p[col + "_threshold"])


# Earlier comparisons use two directions of NLI and Qwen, and two Kev checkpoints.
frozen = read_json("kev_v2/frozen_v2.json")
assert frozen["kev1"]["threshold"] == read_json("kev_v2/research/frozen.json")["thresholds"]["kev1"]


def logp(p):
    def clip(q):
        return max(1e-7, min(1 - 1e-7, q))
    return math.log(clip(p) / clip(1 - p))


v2_raw = defaultdict(dict)
for k, p in pairs.items():
    q = sum(logp(s) for s in qwen[k]) / 2
    v = logp(kev1[k])
    go = min(qwen[k]) >= 0.5
    for name, r in frozen.items():
        if name == "pilot":
            continue
        w = fresh[r["epoch"] or 1][k]
        score = dict(nli=nli[k][0], nli_both=min(nli[k]), kev1=kev1[k], qwen_pair=q, fusion=v + q/3,
                     kev_v2=w, v2_pair=w + q/3, blend=(w + v/3 + q)/3,
                     guard=float(go and kev1[k] >= frozen["kev1"]["threshold"]))
        v2_raw[name][k] = score[r["formula"]]

    def passed(name):
        return v2_raw[name][k] >= frozen[name]["threshold"]

    v2_raw["guard_v2"][k] = float(go and passed("kev_v2"))
    v2_raw["guard_tight"][k] = float(go and passed("kev_v2_strict"))
    v2_raw["guard_qwen"][k] = float(go)
    sensitivity = dict(nli=passed("nli"), nli_both=passed("nli_both"),
        guard=passed("guard"), guard_v2=go and passed("kev_v2"),
        guard_first_strict=go and passed("kev1_strict"),
        guard_retrained_strict=go and passed("kev_v2_strict"),
        both_kev=go and passed("kev1") and passed("kev_v2"),
        both_kev_strict=go and passed("kev1_strict") and passed("kev_v2_strict"))
    assert all(int(p[m]) == v for m, v in sensitivity.items()), k
for m, data in v2_raw.items():
    epoch = {"guard_v2": 1, "guard_tight": 2, "guard_qwen": 0}.get(m, frozen.get(m, {}).get("epoch"))
    threshold = frozen[m]["threshold"] if m in frozen else 1.0
    register(V2, "", m, m, epoch, threshold, data,
             "kev_v2/{ext,pub}_{nli,kev,qwen}.json + run/e{1,2}.json + pub_e{1,2}.json",
             add=m.endswith("_strict"))
for m in sensitivity:
    catalog[V2, "sensitivity", m] = dict(experiment=V2, policy="sensitivity", method=m, step_or_epoch="",
        score_field="", threshold_field="", accept_field=m, threshold="", value_origin="原逐对判定",
        score_source="kev_v2/sensitivity_rows.csv")
assert {x["score_field"] for x in catalog.values()} - {""} == {x for x in next(iter(pairs.values())) if x.endswith("_score")}
assert len({tuple(r) for r in pairs.values()}) == 1
csv_out("pairs_841.csv", list(pairs.values()))
csv_out("methods.csv", list(catalog.values()))
print("Pairs:", len(pairs), "fields:", len(next(iter(pairs.values()))), "method entries:", len(catalog))


def ratio(a, b):
    return a/b if b else None


@lru_cache(None)
def subset(split, dim="", group=""):
    return [p for p in pairs.values() if (split == "all_cross" or p["split"] == split)
            and (not dim or p[dim] == group)]


@lru_cache(None)
def metrics(field, split, dimension="", group=""):
    rs = subset(split, dimension, group)
    c = Counter((r["vote"], int(r[field])) for r in rs)
    tp, fp, fn, tn = [c[x] for x in [("Y", 1), ("N", 1), ("Y", 0), ("N", 0)]]
    x, n = c["X", 1], c["X", 1] + c["X", 0]
    assert rs, (split, dimension, group)
    return dict(n=len(rs), yn=tp+fn+fp+tn, pos=tp+fn, neg=fp+tn, tp=tp, fp=fp, fn=fn, tn=tn,
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, fp+tn), frr=ratio(fn, tp+fn),
                recall=ratio(tp, tp+fn), precision=ratio(tp, tp+fp), wrong=x, wrong_n=n,
                wrong_rate=ratio(x, n), uncertain=c["D", 1]+c["U", 1], accepted=sum(v for (_, a), v in c.items() if a))


@lru_cache(None)
def auc(field, split):
    rs = subset(split)
    pos, neg = [sorted(float(r[field]) for r in rs if r["vote"] == vote) for vote in "YN"]
    num = sum(bisect_left(neg, v) + bisect_right(neg, v) for v in pos)
    return num / (2 * len(pos) * len(neg))


def same(value, expected):
    if expected is None:
        return value == ""
    return value != "" and math.isclose(float(value), expected, rel_tol=0, abs_tol=1e-12)


def lookup(stage, rule, name):
    if name.startswith("historical_"):
        return catalog[NEXT, "main", name.removeprefix("historical_")]
    if stage == HEAD and name != "head":
        stage = SOLO
    return catalog[stage, rule, name]


def validate_score(stage, stem, r):
    split = r.get("split", "all_cross")
    assert split in PARTS.values()
    rule = r.get("budget", r.get("policy", "cal" if stage == CAL else "sensitivity" if stem.startswith("sensitivity") else ""))
    method = r.get("method", "head")
    model = lookup(stage, rule, method)
    identity = (stage, stem, split, rule, method)
    if "threshold" in r:
        assert float(r["threshold"]) == model["threshold"], identity
    if "step" in r or "epoch" in r:
        assert int(r.get("step", r.get("epoch"))) == model["step_or_epoch"], identity
    if stem.endswith("paired"):
        target = lookup(stage, rule, r["baseline"])
        a, b = [metrics(m["accept_field"], split)[r["metric"]] for m in [model, target]]
        delta = 100*(a-b) if a is not None and b is not None else None
        assert same(r["delta_pp"], delta), (identity, r["baseline"], a, b)
        assert int(r["groups"]) == len({p["id"] for p in subset(split) if p["vote"] in ("Y", "N")})
        return
    dim, group = "", ""
    if stem in ("groups", "sensitivity"):
        group = r.get("group", r.get("genre"))
        if group != "all":
            dim = r.get("dimension", "book")
    point = metrics(model["accept_field"], split, dim, group)
    columns = dict(wrong_pair_accept="wrong", wrong_pair_n="wrong_n", uncertain_accept="uncertain")
    for column, v in r.items():
        tag = columns.get(column, column)
        if tag in point:
            assert same(v, point[tag]), (identity, group, tag, v, point[tag])
    if r.get("auc"):
        assert same(r["auc"], auc(model["score_field"], split)), (identity, "auc")
    verified[stage, stem] += 1


def validate_chinese(stage, r):
    if stage == NEXT:
        split, rule = PARTS[r["分区"]], BUDGET[r["验证档位"]]
        method = r.get("编号", r["实验"])
        group = r.get("文体或历史来源", "")
    elif stage == EIGHT:
        split, rule = "all_cross", "ordinary" if r["验证定阈规则"] == "常规" else "midpoint"
        method, group = r["实验"], ""
    else:
        split = {"跨来源留出": "external", "公开补充": "public"}.get(r["分组"], "all_cross")
        rule = "main" if r["验证约束"] == "10%" else "tight"
        method, group = "hard", r["分组"] if r["维度"] == "文体" else ""
    m = catalog[stage, rule, method]
    z = metrics(m["accept_field"], split, "book" if group else "", group)
    counts = dict(异名对="n", 共识数="yn", 共识对="yn", 正例="pos", 负例="neg", 正确接受="tp", 误收="fp", 误拒="fn",
                  正确拒绝="tn", 错配放行数="wrong", 错配总数="wrong_n", 不确定放行数="uncertain",
                  本轮正确接受="tp", 本轮误收="fp", 本轮放过错配="wrong")
    pct = dict(F1="f1", 精确率="precision", 召回率="recall", 误收率="fpr", 误拒率="frr", 错配放行率="wrong_rate",
               本轮纯Kev接受F1="f1", 本轮误收率="fpr", 本轮误拒率="frr", 本轮精确率="precision")
    for col in counts.keys() & r.keys():
        assert int(r[col]) == z[counts[col]], (stage, split, method, group, col)
    for col in pct.keys() & r.keys():
        value = z[pct[col]]
        assert r[col] == (f"{value:.2%}" if value is not None else ""), (stage, split, method, group, col, r[col], value)
    if "AUC" in r:
        assert r["AUC"] == f"{auc(m['score_field'], split):.2%}"
    if "阈值" in r or "判定阈值" in r:
        assert float(r.get("阈值", r.get("判定阈值"))) == m["threshold"]


for stage in [NEXT, EIGHT, CAL, SOLO, HEAD, V2]:
    stems = ["metrics", "groups", "paired"]
    stems += {NEXT: ["Kev分文体结果", "Kev实验汇总"], EIGHT: ["补充实验"], SOLO: ["单模型分组结果"],
              V2: ["sensitivity", "sensitivity_paired", "auc_comparison"]}.get(stage, [])
    for stem in stems:
        path = f"{stage}/{stem}.csv"
        keep = []
        for r in rows(path):
            if "分区" in r and r["分区"] not in PARTS:
                continue
            if "维度" in r and r["维度"] not in {"总体", "文体", "分区"}:
                continue
            if "split" in r and r["split"] not in PARTS.values():
                continue
            if stem.isascii():
                validate_score(stage, stem, r)
            else:
                validate_chinese(stage, r)
            keep.append(r)
        csv_out("tables/" + path, keep)
print("Verified original numeric summaries", verified)


# Diagnostic public replay, kept separate from all primary SFT metrics.
from shutil import copyfile

diag = OUT / "replay_诊断性计分"
diag.mkdir(parents=True, exist_ok=True)
replay_fields = [v["accept_field"].removesuffix("_accept") for (stage, b, m), v in catalog.items() if stage == NEXT]
variants = {"strict", "reference_Y"} | set(replay_fields) | {f"{name}_confirmed" for name in replay_fields}
assert len(variants) == 116
seen = defaultdict(set)
summary = defaultdict(Counter)
metrics5 = ("activity_name", "edge_only", "travel_info", "overall", "overall_fixed_attrs")
for r in rows("kev_next/cross_replay_rows.csv"):
    doc, method = r["id"], r["method"]
    meta = documents[doc]
    assert doc not in seen[method] and method in variants
    seen[method].add(doc)
    assert (r["genre"], r["partition"]) == (meta["genre"], meta["partition"])
    if method == "strict":
        added = []
    elif method == "reference_Y":
        added = [p["key"] for p in by_id[doc] if p["vote"] == "Y"]
    else:
        field = method.removesuffix("_confirmed") + "_accept"
        added = [p["key"] for p in by_id[doc] if int(p[field]) and
                 (not method.endswith("_confirmed") or p["vote"] == "Y")]
    assert r["adds"] == "|".join(sorted(added)), (doc, method)
    n = len(added)
    tp, edge, attr, overall, fixed = (int(r[m + "_tp"]) for m in metrics5)
    assert tp == int(meta["activity_name_tp"]) + n
    assert fixed == int(meta["overall_tp"]) + n + edge - int(meta["edge_only_tp"])
    assert overall == fixed + attr - int(meta["travel_info_tp"])
    for dim, group in [("overall", "all"), ("genre", r["genre"]), ("partition", r["partition"])]:
        agg = summary[dim, group, method]
        agg["n"] += 1
        agg["added"] += n
        for name in metrics5:
            old = "overall" if name == "overall_fixed_attrs" else name
            agg[name + "_instance"] += int(r[name + "_tp"])
            agg[name + "_only"] += int(meta[old + "_tp"]) + (n if old in ("overall", "activity_name") else 0)
            for suffix in ("_predicted", "_gold"):
                agg[name + suffix] += int(meta[old + suffix])
assert set(seen) == variants and all(ids == set(documents) for ids in seen.values())
summary_keys = set()
for r in rows("kev_next/cross_replay.csv"):
    key = (r["dimension"], r["group"], r["method"])
    q = summary[key]
    label = key + (r["variant"], r["metric"])
    assert label not in summary_keys
    summary_keys.add(label)
    assert int(r["n"]) == q["n"] and int(r["added"]) == q["added"]
    name = r["metric"]
    tp, p, g = (int(r[c]) for c in ("tp", "predicted", "gold"))
    assert tp == q[name + "_" + r["variant"].removeprefix("name_")]
    assert (p, g) == (q[name + "_predicted"], q[name + "_gold"])
    # Chain replay defines empty denominators as 0, in contrast to the blank Kev cells.
    assert same(r["precision"], tp/p if p else 0) and same(r["recall"], tp/g if g else 0)
    assert same(r["f1"], 2*tp/(p+g) if p+g else 0)
assert len(summary_keys) == 10440
for f in ("cross_replay.csv", "cross_replay_rows.csv"):
    source = ROOT / NEXT / f
    copyfile(source, diag / f)
    assert source.read_bytes() == (diag / f).read_bytes()
print("Verified", sum(map(len, seen.values())), "replay rows and", len(summary_keys), "summaries")


note = """# Kev 与 NLI 异名活动判定

[逐对全表](pairs_841.csv) 覆盖 715 篇公开文本中有异名对的 350 篇，共 841 对。external 是原留出 200 篇中的 169 对，public 是公开补充 515 篇中的 672 对。仅保留这两区及汇总表的 all_cross 合计，排除历史测试 213 对及训练、验证样本。分区汇总的合计行不能与两个分区再相加。

## 如何定位一对活动

- key 是唯一键，no 只在分区内唯一。id 关联上游篇目，book 是文体，source 是来源。预测名称 p 位于预测 chains[pi].nodes[i]，参考名称 g 位于参考 chains[gi].nodes[j]，下标从 0 开始。actor 为参考人物，pred_actor 为预测人物。仅收录上游已对齐且归一化名称不同的活动。
- a、b 是两次独立 AI 投票。vote 中 Y 为接受，N 为拒绝，X 为上游错配，D 为分歧，U 为存疑。Y 342 对和 N 220 对来自 286 篇，用于计算接受类 F1。另有 X 223 对、D 53 对、U 3 对。external 的 169 对有 reason_a、reason_b，public 原票表没有理由列，672 对均留空。
- [当前请求](requests_841.jsonl) 按原行保留 kev_next/test_inputs.jsonl 中的 841 个请求。与 kev_solo 及 kev_v2 对应输入一致。[早期请求](requests_kev1_841.jsonl) 来自 kev_v2/pilot_ext.jsonl 与 public_old.jsonl。两版上下文最多各 196、115 词。cli/ 保留 kev_next 四组公开输出，每组 841 行。正文片段沿用本包逐篇署名与授权条件，仅供本地非商业研究。

## 列与原始文件

逐对表前 198 列按原顺序保留 outputs/kev_next/all_details.csv 的公开行。追加 kev_v2/external.jsonl、public_pairs.jsonl 的坐标及上游人物信息，合并 kev_solo/head/all_scores.csv、kev_v2/details.csv、sensitivity_rows.csv。同名列逐值一致后只留一列。两份原票来自 kev_v2/vote_a.csv、vote_b.csv 或 public_a.csv、public_b.csv。

[方法索引](methods.csv) 按实验和档位列出分数、阈值与判定所在列，不同实验可共用对照列。score ≥ threshold 时 accept 为 1。保留原始数值字符串，请用文本方式读取 CSV，尤其不要截短校准阈值。nli_ab、nli_ba 和 qwen_ab、qwen_ba 分别按参考到预测、预测到参考的顺序记录双向分数。Qwen 与融合列属于早期对照。

- 主实验 main 无后缀，mid 和 tight 各有同名后缀。repeat_E2、repeat_E3_10、E8_repeat 是换种子复验。E8 与 E8_repeat 默认采用 midpoint，和主实验 mid 分开。E0_cal 与 E3_10_cal 为补充校准。
- 原表缺少的 13 组逐对列按原始分数和锁定规则补齐，见方法索引 value_origin。它们包括 E8 两种子的 ordinary、三个 E8 对照的 midpoint 和 kev_v2 的八组 strict。阈值取自对应 locked.json、calibration/cut.json 或 frozen_v2.json，沿用原评分公式，未重新定阈。
- tables/ 保留 outputs/ 下对应实验的原始字段和行序。metrics 为分区，groups 为分文体或来源，paired 为配对比较。中文表为原显示精度，精确值以英文表为准。部分原表附有选点时的验证统计量。空白指标表示原表未定义。

## 检查与回放

已逐键核对双票、名称、坐标、两版请求、原模型分数、阈值及判定，并按分区和文体复算混淆计数及指标。未重新运行模型。配对差值已核对，置信区间沿用原表。

replay_诊断性计分/ 仅收录 kev_next 的 715 篇固定抽取结果回放。cross_replay_rows.csv 的 adds 以 | 分隔逐对 key，cross_replay.csv 为汇总。name_only 仅补名称，name_instance 同步重算相邻边和属性。reference_Y 及 confirmed 使用事后票，只供诊断。回放中的零分母按原程序记 0。
"""
(OUT / "README.md").write_text(note, encoding="utf-8")
print("Complete", OUT)
