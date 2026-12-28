"""从两份已完成的 SFT 评分表重建中文报告。仅使用 Python 标准库。"""

import csv
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SCORES = HERE.parent / "cross_all" / "scores"
OLD = HERE.parent / "sft_cross_genre" / "scores"
SCOPES = {"all": "全数据集", "generalization": "原泛化测试", "public": "公开补充",
          "restricted": "受限补充", "supplemental": "补充合计"}
METRICS = {
    "overall": "整体", "activity_name": "活动名称", "edge_only": "有向相邻边",
    "person": "人物", "activity": "活动", "travel": "出行", "time": "时间",
    "content": "内容", "chain_order": "链顺序", "travel_mode": "出行方式",
    "travel_duration": "出行时长", "travel_info": "出行属性",
    "activity_name_unscoped": "不限人物的活动名称", "edge_unscoped": "不限人物的相邻边",
}
COUNTS = {
    "json_valid": "格式有效篇数", "invalid": "格式无效篇数", "parse_errors": "解析错误篇数",
    "schema_errors": "结构错误篇数", "exact_match": "完全匹配篇数", "gold_empty": "参考为空篇数",
    "empty_correct": "空参考正确篇数", "empty_false_positive": "空参考误报篇数",
    "empty_invalid": "空参考无效篇数", "nonempty": "参考非空篇数",
    "nonempty_missed": "非空参考有效空输出篇数", "nonempty_invalid": "非空参考无效篇数",
}


def check(condition, what):
    if not condition:
        raise ValueError(f"核对未通过，停止导出。{what}")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def ratio(a, b):
    return a / b if b else None


def validated_rows():
    summary = json.loads((SCORES / "summary.json").read_text(encoding="utf-8-sig"))
    check(summary["status"] == "public_only" and not summary["provisional"],
          "此脚本适用于已完成的公开版评分，请核实新版覆盖范围及授权状态。")
    items = read(SCORES / "per_item.csv")
    by_id = {r["id"]: r for r in items}
    old = read(OLD / "per_item.csv")
    partitions = summary["partition_coverage"]
    check(len(by_id) == len(items) == summary["scored"], "逐篇结果条数或唯一性")
    check(len(old) == len({r["id"] for r in old}) == partitions["generalization"]["scored"]
          and all(by_id[r["id"]]["partition"] == "generalization" and
                  all(by_id[r["id"]][k] == v for k, v in r.items()) for r in old),
          "原测试与合并表的逐篇结果")

    # 公开两分区均已完成。按文体将未取得的篇数归入受限补充。
    check(all(not partitions[k]["missing"] for k in ("generalization", "public"))
          and summary["remaining"] == summary["restricted_missing"] == partitions["restricted"]["missing"],
          "未评分原因")
    expected = {k: {} for k in SCOPES}
    for row in summary["genre_coverage"]:
        genre = row["genre"]
        check(not row["pending_predictions"] and row["scored"] + row["missing_references"] == row["expected"],
              genre)
        expected["all"][genre] = row["expected"]
        expected["generalization"][genre] = row["generalization"]
        expected["public"][genre] = row["public"]
        expected["restricted"][genre] = row["restricted"] + row["missing_references"]
        expected["supplemental"][genre] = row["expected"] - row["generalization"]
        check(expected["public"][genre] + expected["restricted"][genre] == expected["supplemental"][genre],
              f"{genre} 补充篇数")
    for scope, genres in expected.items():
        genres["all"] = sum(genres.values())
        if scope in partitions:
            check(genres["all"] == partitions[scope]["expected"], scope)
    check(expected["all"]["all"] == summary["declared"], "总篇数")

    def selected(r):
        # generalization 在 split 和 partition 下重复，只取后者。
        return r["dimension"] in ("overall", "genre", "partition", "partition_genre") or (
            r["scope"] == "supplemental" and r["dimension"] in ("split", "split_genre"))

    groups = {(r["scope"], r["category"]): r for r in read(SCORES / "groups.csv") if selected(r)}
    metrics = {(r["scope"], r["category"], r["metric"]): r
               for r in read(SCORES / "metrics.csv") if selected(r)}
    results = {}
    for scope, genres in expected.items():
        subset = [r for r in items if scope in ("all", r["partition"], r["split"])]
        for genre, total in genres.items():
            if not total:
                continue
            key = scope, genre
            data = [r for r in subset if genre in ("all", r["genre"])]
            n = len(data)
            missing = total - n
            check(missing == (expected["restricted"].get(genre, 0)
                              if scope in ("all", "restricted", "supplemental") else 0), key)
            out = {"范围": SCOPES[scope], "文体": "全部文体" if genre == "all" else genre,
                   "计划篇数": total, "已评篇数": n, "未评篇数": missing, "覆盖率": n / total,
                   "未评原因": "缺少已授权解压的受限材料" if missing else ""}
            results[key] = out
            if not n:
                check(key not in groups, key)
                continue
            group = groups[key]
            check(int(group["n"]) == n and group["provisional"] == "0", key)
            for name, label in METRICS.items():
                m = metrics[scope, genre, name]
                cols = ("tp", "predicted", "gold")
                counts = tuple(sum(int(r[f"{name}_{c}"]) for r in data) for c in cols)
                check(counts == tuple(int(m[c]) for c in cols) and int(m["n"]) == n, (key, name))
                tp, pred, ref = counts
                f1 = ratio(2 * tp, pred + ref)
                check((f1 is None and m["f1_defined"] == "False" and not group[name + "_f1"]) or
                      (f1 is not None and m["f1_defined"] == "True" and math.isclose(float(m["f1"]), f1)
                       and math.isclose(float(group[name + "_f1"]), f1)), (key, name, "F1"))
                out[label + "F1"] = f1
                if name == "overall":
                    out.update({"精确率": ratio(tp, pred), "召回率": ratio(tp, ref),
                                "整体F1下限95%": float(m["f1_low"]), "整体F1上限95%": float(m["f1_high"])})
            for name in ("overall", "activity_name", "edge_only"):
                for c, label in (("tp", "命中数"), ("predicted", "预测数"), ("gold", "参考数")):
                    out[METRICS[name] + label] = int(metrics[scope, genre, name][c])
            d = {k: int(group[k]) for k in COUNTS}
            for k, label in COUNTS.items():
                if k in data[0]:
                    check(d[k] == sum(int(r[k]) for r in data), (key, k))
                out[label] = d[k]
            check(n == d["json_valid"] + d["invalid"] == d["gold_empty"] + d["nonempty"]
                  and d["invalid"] == d["parse_errors"] + d["schema_errors"] == d["empty_invalid"] + d["nonempty_invalid"]
                  and d["gold_empty"] == d["empty_correct"] + d["empty_false_positive"] + d["empty_invalid"], key)
            out["格式有效率"] = d["json_valid"] / n
            out["空参考误报率"] = ratio(d["empty_false_positive"], d["gold_empty"])
            out["非空参考失败率"] = ratio(d["nonempty_missed"] + d["nonempty_invalid"], d["nonempty"])

    check(all(r["gold_empty"] == "1" or r["exact_match"] == "0" for r in items), "发现非空完全匹配")
    return results


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def render(rows):
    total = rows["all", "all"]
    genres = [g for s, g in rows if s == "all" and g != "all"]
    lines = []
    add = lines.append
    add("# Qwen3-4B SFT 在 RL-test 跨文体数据上的泛化表现\n")
    add(f"**已评 {total['已评篇数']} / {total['计划篇数']:,} 篇，覆盖 {pct(total['覆盖率'])}。"
        f"已评部分整体 micro-F1 为 {pct(total['整体F1'])}。** "
        f"活动名称 F1 为 {pct(total['活动名称F1'])}，同一人物的有向相邻边 F1 为 {pct(total['有向相邻边F1'])}"
        f"（命中 {total['有向相邻边命中数']} 条，预测 {total['有向相邻边预测数']:,} 条，参考 {total['有向相邻边参考数']:,} 条）。\n")
    add("[中文汇总 CSV](SFT泛化汇总.csv) · [逐篇查看](../cross_all/review.html) · "
        "[完整指标及分子分母](../cross_all/scores/metrics.csv) · [来源与许可](../cross_all/README.md)\n")
    add("## 各分区表现\n")
    add("| 范围 | 已评 / 计划 | 覆盖率 | 整体 F1 | 95% 区间 | 精确率 | 召回率 | 格式有效 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for scope in SCOPES:
        r = rows[scope, "all"]
        ci = (f"{pct(r['整体F1下限95%'])} 至 {pct(r['整体F1上限95%'])}" if r["已评篇数"] else "—")
        add(f"| {r['范围']} | {r['已评篇数']} / {r['计划篇数']:,} | {pct(r['覆盖率'])} | "
            f"{pct(r.get('整体F1'))} | {ci} | {pct(r.get('精确率'))} | {pct(r.get('召回率'))} | {r.get('格式有效篇数', '—')} |")
    missing = "、".join(f"{g} {rows['restricted', g]['计划篇数']} 篇" for g in genres if ("restricted", g) in rows)
    add(f"\n原泛化测试、公开补充和受限补充是三个互斥分区。补充合计包含后两项，不能重复相加。"
        f"原报告未取得已授权解压的受限材料，缺少{missing}。未评篇目不计入任何得分。\n")
    add("## 八类文体的结果\n")
    add("分区两列分别给出已评篇数和整体 F1。合并列按已评样本的事实数重新计算。\n")
    add("| 文体 | 已评 / 计划 | 原泛化测试 | 公开补充 | 合并 F1 | 活动名称 F1 | 相邻边 F1 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for genre in genres:
        r = rows["all", genre]
        parts = []
        for scope in ("generalization", "public"):
            p = rows.get((scope, genre))
            parts.append(f"{p['已评篇数']} 篇 · {pct(p['整体F1'])}" if p else "—")
        add(f"| {genre} | {r['已评篇数']} / {r['计划篇数']} | {parts[0]} | {parts[1]} | "
            f"{pct(r.get('整体F1'))} | {pct(r.get('活动名称F1'))} | {pct(r.get('有向相邻边F1'))} |")
    scored = [rows["all", g] for g in genres if rows["all", g]["已评篇数"]]
    low, *_, high = sorted(scored, key=lambda x: x["整体F1"])
    add(f"\n已评文体中，{high['文体']}的整体 F1 最高（{pct(high['整体F1'])}），"
        f"{low['文体']}最低（{pct(low['整体F1'])}）。来源和文体有重叠，各组样本数也不同，分数差异不能单独归因于文体。\n")
    add("## 空链与格式错误\n")
    add(f"- {total['参考非空篇数']} 篇参考非空，模型在 {total['非空参考有效空输出篇数']} 篇中输出有效空链，"
        f"另有 {total['非空参考无效篇数']} 篇格式无效，两项合计占非空参考的 {pct(total['非空参考失败率'])}。")
    add(f"- {total['参考为空篇数']} 篇参考为空，模型在 {total['空参考误报篇数']} 篇中误报"
        f"（{pct(total['空参考误报率'])}）。全部 {total['完全匹配篇数']} 篇完全匹配均为空链。\n")
    add("## 如何复核\n")
    add(f"- 采用第 3 轮 SFT 适配器及原评分器的严格有向相邻边口径。先对齐人物，再比较事实。"
        f"精确率 = 命中数 / 预测数，召回率 = 命中数 / 参考数。"
        f"整体 micro-F1 = 2 × {total['整体命中数']:,} / ({total['整体预测数']:,} + {total['整体参考数']:,})。"
        "分项也按各自的事实数计算。格式无效的篇目保留参考事实，按零个预测事实计。")
    add("- 表内横线和 CSV 的空白得分表示无已评样本或分母为零。F1 为 0.00% 表示分母非零且没有命中。"
        "CSV 中“全部文体”行是该范围的小计，各范围只列有计划样本的文体。")
    add("- 95% 区间沿用合并报告在各组内按篇重采样 5,000 次得到的百分位区间。"
        "参考由模型预标注并经部分复核。区间未覆盖标注误差、来源变化和重复推理的波动。")
    add("- 脚本核对[原测试逐篇评分](../sft_cross_genre/scores/per_item.csv)与[合并逐篇评分](../cross_all/scores/per_item.csv)"
        "的共有字段，按唯一 ID 汇总，逐组复算各项 F1 并核验篇数。数据版本为 RL-test 57daf5f7。仅供非商业研究使用。\n")
    add("在 RYX 根目录运行以下 PowerShell 命令即可用已有评分表重新生成两份文件。\n")
    add("```powershell\n.\\RL-test\\.venv\\Scripts\\python.exe -B -X utf8 outputs/kev_next/sft_summary.py\n```")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rows = validated_rows()
    report = render(rows)
    with (HERE / "SFT泛化汇总.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows["all", "all"].keys())
        writer.writeheader()
        for _, row in sorted(rows.items(), key=lambda pair: pair[0][1] != "all"):
            writer.writerow({k: f"{v:.6%}" if isinstance(v, float) else v for k, v in row.items()})
    (HERE / "SFT泛化说明.md").write_text(report, encoding="utf-8")
    print(f"核对通过，共导出 {len(rows)} 行，已评 {rows['all', 'all']['已评篇数']} 篇。")
