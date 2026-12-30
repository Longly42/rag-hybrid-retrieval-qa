"""五类失败归因：把一次多 Agent 评测里「没答对」的题分到五类，给出计数和 qid 列表（step17）。

为什么归因要单写一个脚本、而不是塞进 eval_agent.py 的汇总里：
    评测汇总回答的是「多 Agent 比基线好还是差」，只需要分子分母；
    归因回答的是「差在哪一步、下一轮改什么」，需要看证据池、最终 sources、终稿引用这些
    中间痕迹（results.jsonl 里只有判分结果，细节在 traces/<qid>.jsonl）。
    两者读同一份结果目录，但一个跑完就能出，一个要回读轨迹，分开写互不拖累。

五类口径（与 PLAN_PERSONAL_AGENT.md step17 一一对应，可多标签；另给互斥主轴）：
    1. 检索未召回 retrieval_miss    正样本，gold 不在证据池（ret_ok=False）
    2. 重排挤落   rerank_dropped    正样本，gold 在池内但没进最终一轮 Executor 的 sources
                                    （池子上限/ContextBuilder 取 Top-N 时被挤掉；缺轨迹时不可判）
    3. 切分打散   split_scatter     正样本，节级命中但 chunk 级未中（引用落到同小节别的块）
    4. 引用编造   fabricated_citation 终稿出现材料里不存在的 [n]（bad>0）
    5. 拒答偏差   refusal_bias      该答却拒（正样本拒答且 gold 在池内 = 真误拒）
                                    / 不该答硬答（负样本没拒答且不是生成失败）

为什么多标签之外还要一份「互斥主轴」：
    五类天生会重叠（例如一条检索没召回的题，最后也常表现为拒答）；各自计数适合回答
    「哪类问题有多少」，但加起来会超过失败题数。主轴对每条未命中的正样本按
    检索未召回 → 重排挤落 → 切分打散 → 引用编造 → 拒答偏差 的顺序取第一个原因，
    保证每条失败题只归一类，适合做「下一轮先修哪一类」的排序。生成失败（err）不进五类，
    单列为「生成失败」——那是系统故障，不是能力问题。

用法（项目根目录，venv 解释器；不调模型、不花 token）：
    python scripts/attribute_failures.py --run-dir runs/agent_eval/120
    python scripts/attribute_failures.py --run-dir runs/agent_eval/120 --out-dir runs/agent_eval/120
    python scripts/attribute_failures.py --run-dir runs/agent_eval/single_120_ds1214   # 无轨迹时自动降级
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT / "runs" / "agent_eval" / "120"

# 五类：key 稳定（写 JSON 用），label 给人看
CATEGORIES: list[tuple[str, str, str]] = [
    ("retrieval_miss", "检索未召回", "gold 不在证据池"),
    ("rerank_dropped", "重排挤落", "gold 在池内但没进最终 evidence"),
    ("split_scatter", "切分打散", "节级命中、chunk 级未中"),
    ("fabricated_citation", "引用编造", "终稿出现非法 [n]"),
    ("refusal_bias", "拒答偏差", "该答却拒 / 不该答硬答"),
]
CAT_KEYS = [k for k, _, _ in CATEGORIES]
PRIMARY_ORDER = CAT_KEYS                 # 主轴优先级：越靠前越接近根因
UNCLASSIFIED = "unclassified"
GENERATION_ERROR = "generation_error"
PRIMARY_LABELS = {
    **{k: label for k, label, _ in CATEGORIES},
    UNCLASSIFIED: "未归类（证据已到位仍没引到 gold）",
    GENERATION_ERROR: "生成失败",
}


# ---------------- 读入 ----------------
def load_rows(results_path: Path) -> list[dict]:
    rows: list[dict] = []
    with results_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("qid"):
                rows.append(row)
    return rows


def load_trace(traces_dir: Path, qid: str) -> list[dict] | None:
    """读某题的轨迹事件；没有轨迹文件返回 None（单 Agent 结果目录通常没有 traces）。"""
    path = traces_dir / f"{qid}.jsonl"
    if not path.exists():
        return None
    events: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


# ---------------- 轨迹里的两个关键集合 ----------------
def final_executor_sources(events: list[dict] | None) -> set[str] | None:
    """最终一轮 Executor 实际拿到的证据 chunk_id 集合（= 拼装后的 sources）。

    没有轨迹或轨迹里没有 executor 事件时返回 None，表示「不可判」，不是空集。
    """
    if not events:
        return None
    last = None
    for ev in events:
        if ev.get("role") == "executor":
            last = ev
    if last is None:
        return None
    return {str(s.get("chunk_id")) for s in (last.get("sources") or []) if s.get("chunk_id")}


def pool_ids_from_trace(events: list[dict] | None) -> set[str] | None:
    """所有 retriever 事件里出现过的证据 chunk_id；无轨迹返回 None。"""
    if not events:
        return None
    ids: set[str] = set()
    seen_retriever = False
    for ev in events:
        if ev.get("role") == "retriever":
            seen_retriever = True
            for e in ev.get("evidence") or []:
                if e.get("chunk_id"):
                    ids.add(str(e["chunk_id"]))
    return ids if seen_retriever else None


# ---------------- 单题判定 ----------------
def attribute_row(row: dict, events: list[dict] | None) -> dict:
    """给一条记录打多标签 + 主轴归属。字段都从 results 行来，轨迹只用于补结构性判断。"""
    qid = str(row.get("qid"))
    is_neg = bool(row.get("neg"))
    gold = set(row.get("gold") or [])
    ok = bool(row.get("ok"))
    sec_ok = bool(row.get("sec_ok"))
    ret_ok = bool(row.get("ret_ok"))
    bad = int(row.get("bad") or 0)
    refused = bool(row.get("refused"))
    err = row.get("err")

    sources = final_executor_sources(events)
    pool_from_trace = pool_ids_from_trace(events)

    labels: list[str] = []
    primary: str | None = None
    notes: list[str] = []

    if err:
        # 生成失败是系统故障不是能力问题：不进五类（也不打任何五类标签），单列主轴
        return {
            "qid": qid, "kind": row.get("kind", ""), "neg": is_neg,
            "labels": [], "primary": GENERATION_ERROR,
            "notes": [f"生成失败：{str(err)[:200]}"],
            "trace": events is not None,
        }

    if is_neg:
        if not refused and not err:
            labels.append("refusal_bias")
            if primary is None:
                primary = "refusal_bias"
                notes.append("负样本硬答：终稿未走拒答")
        if bad > 0:
            labels.append("fabricated_citation")
        return {
            "qid": qid, "kind": row.get("kind", ""), "neg": True,
            "labels": labels, "primary": primary, "notes": notes,
            "trace": events is not None,
        }

    # ---- 正样本 ----
    if not ret_ok:
        labels.append("retrieval_miss")
    if ret_ok and sources is not None and not (gold & sources):
        labels.append("rerank_dropped")
    if sec_ok and not ok:
        labels.append("split_scatter")
    if bad > 0:
        labels.append("fabricated_citation")
    if refused and ret_ok and not err:
        labels.append("refusal_bias")

    if not ok and primary is None:
        if "retrieval_miss" in labels:
            primary = "retrieval_miss"
        elif "rerank_dropped" in labels:
            primary = "rerank_dropped"
        elif "split_scatter" in labels:
            primary = "split_scatter"
        elif "fabricated_citation" in labels:
            primary = "fabricated_citation"
        elif "refusal_bias" in labels:
            primary = "refusal_bias"
        else:
            primary = UNCLASSIFIED
            if ret_ok and sources is not None and (gold & sources):
                notes.append("gold 已进最终 sources 但引用的块不是 gold")
            elif sources is None:
                notes.append("无轨迹，结构性归因不可判")

    if pool_from_trace is not None and ret_ok and not (gold & pool_from_trace):
        # results 说 ret_ok 但轨迹证据池里没有 gold：记录冲突提醒，不推翻 results
        notes.append("注意：结果行 ret_ok=True 但轨迹证据池未出现 gold")

    return {
        "qid": qid, "kind": row.get("kind", ""), "neg": False,
        "labels": labels, "primary": primary, "notes": notes,
        "trace": events is not None,
        "gold_in_pool": ret_ok,
        "gold_in_sources": None if sources is None else bool(gold & sources),
        "verdict": row.get("verdict", ""),
        "rounds": row.get("rounds"),
        "bad": bad,
    }


# ---------------- 汇总 ----------------
def attribute_dir(run_dir: Path) -> dict:
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise FileNotFoundError(f"找不到评测结果：{results_path}")
    rows = load_rows(results_path)
    traces_dir = run_dir / "traces"

    details = [attribute_row(r, load_trace(traces_dir, str(r["qid"]))) for r in rows]
    pos = [d for d in details if not d["neg"]]
    neg = [d for d in details if d["neg"]]

    counts: dict[str, list[str]] = {k: [] for k in CAT_KEYS}
    for d in details:
        for lab in d["labels"]:
            counts[lab].append(d["qid"])
    primary: dict[str, list[str]] = {}
    for d in details:
        if d["primary"]:
            primary.setdefault(d["primary"], []).append(d["qid"])

    by_kind: dict[str, dict] = {}
    for d in pos:
        if d["primary"] is None:
            continue
        g = by_kind.setdefault(d["kind"] or "(none)", {})
        g[d["primary"]] = g.get(d["primary"], 0) + 1

    return {
        "run_dir": str(run_dir),
        "n": len(rows),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "n_trace": sum(1 for d in details if d["trace"]),
        "trace_available": sum(1 for d in details if d["trace"]) > 0,
        "pos_ok": sum(1 for r in rows if not r.get("neg") and r.get("ok")),
        "pos_miss": sum(1 for r in rows if not r.get("neg") and not r.get("ok")),
        "errors": sum(1 for d in details if d["primary"] == GENERATION_ERROR),
        "counts": {k: {"label": dict((a, b) for a, b, _ in CATEGORIES)[k],
                       "n": len(counts[k]), "qids": counts[k]} for k in CAT_KEYS},
        "primary": {k: {"label": PRIMARY_LABELS[k], "n": len(v), "qids": v}
                    for k, v in sorted(primary.items(), key=lambda kv: -len(kv[1]))},
        "by_kind": by_kind,
        "details": details,
    }


# ---------------- 渲染 ----------------
def _base_text(key: str, n_pos: int, n_total: int) -> str:
    """每类的分母不一样，写清楚避免把不同基数的百分比放一起比。"""
    if key == "refusal_bias":
        return f"/{n_total} 题内（正样本真误拒 + 负样本硬答）"
    return f"/{n_pos} 正样本"


def _count_text(result: dict, key: str) -> str:
    """无轨迹时「重排挤落」不是 0，而是不可判。"""
    c = result["counts"][key]
    if key == "rerank_dropped" and not result["trace_available"]:
        return "—（无轨迹，不可判）"
    base = _base_text(key, result["n_pos"], result["n"])
    return f"{c['n']} {base}"


def render_markdown(result: dict) -> str:
    n_pos, n_neg, n = result["n_pos"], result["n_neg"], result["n"]
    lines: list[str] = []
    lines.append("# 五类失败归因（step17）")
    lines.append("")
    lines.append(f"- 结果目录：`{result['run_dir']}`")
    lines.append(f"- 题数：{n}（正 {n_pos} / 负 {n_neg}）· 正样本命中 {result['pos_ok']} · 未命中 {result['pos_miss']} · 生成失败 {result['errors']}")
    lines.append(f"- 轨迹：{result['n_trace']}/{n} 题" + ("" if result["n_trace"] else "（无轨迹：重排挤落不可判）"))
    lines.append("")
    lines.append("## 五类计数（多标签，可重叠）")
    lines.append("")
    lines.append("| 类别 | 题数 | 口径 | qid |")
    lines.append("| --- | --- | --- | --- |")
    for key in CAT_KEYS:
        c = result["counts"][key]
        qids = ", ".join(c["qids"]) or "—"
        lines.append(f"| {c['label']}（{key}） | {_count_text(result, key)} | {dict((a, b) for a, b, _ in CATEGORIES)[key]} | {qids} |")
    lines.append("")
    lines.append("说明：五类可重叠，计数加起来会大于失败题数；`refusal_bias` 同时覆盖正样本「该答却拒」与负样本「不该答硬答」。"
                 "`rerank_dropped` 依赖轨迹里最终一轮 executor 的 sources，无轨迹的目录不判这一类。")
    lines.append("")
    lines.append("## 互斥主轴（每条失败只归一类）")
    lines.append("")
    lines.append("主轴顺序：检索未召回 → 重排挤落 → 切分打散 → 引用编造 → 拒答偏差 → 未归类；生成失败单列。")
    lines.append("")
    lines.append("| 主轴类别 | 题数 | qid |")
    lines.append("| --- | --- | --- |")
    order = [k for k in CAT_KEYS if k in result["primary"]] + [UNCLASSIFIED, GENERATION_ERROR]
    for key in order:
        item = result["primary"].get(key)
        if not item:
            continue
        lines.append(f"| {item['label']} | {item['n']} | {', '.join(item['qids'])} |")
    if not result["primary"]:
        lines.append("| （无失败题） | 0 | — |")
    lines.append("")
    if result["by_kind"]:
        lines.append("## 正样本主轴按 kind")
        lines.append("")
        kinds = sorted(result["by_kind"])
        cols = [k for k in CAT_KEYS + [UNCLASSIFIED] if any(k in result["by_kind"][kd] for kd in kinds)]
        lines.append("| kind | " + " | ".join(PRIMARY_LABELS[c] for c in cols) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in cols) + " |")
        for kd in kinds:
            lines.append(f"| {kd} | " + " | ".join(str(result["by_kind"][kd].get(c, 0)) for c in cols) + " |")
        lines.append("")
    return "\n".join(lines)


def print_report(result: dict) -> None:
    n = result["n"]
    print("=" * 72)
    print(f"五类失败归因：{result['run_dir']}")
    print(f"{n} 题（正 {result['n_pos']} / 负 {result['n_neg']}）· 正样本命中 {result['pos_ok']} / 未中 {result['pos_miss']}"
          f" · 生成失败 {result['errors']} · 轨迹 {result['n_trace']}/{n}")
    print("-" * 72)
    print("五类计数（多标签，可重叠）：")
    for key in CAT_KEYS:
        c = result["counts"][key]
        qids = " ".join(c["qids"]) or "—"
        print(f"  {c['label']:<6} {_count_text(result, key):<26} {qids}")
    print("-" * 72)
    print("互斥主轴：")
    for key, item in result["primary"].items():
        print(f"  {item['label']:<26} {item['n']:>3}  {' '.join(item['qids'])}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="五类失败归因（读 results.jsonl + traces，不调模型）")
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR), help="评测结果目录（含 results.jsonl）")
    ap.add_argument("--out-dir", default="", help="写 attribute.json / attribute.md 的目录（默认不写）")
    ap.add_argument("--json", action="store_true", help="打印 JSON（含逐题明细）而不是表格")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    try:
        result = attribute_dir(run_dir)
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "attribute.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "attribute.md").write_text(render_markdown(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)
        if args.out_dir:
            print(f"已写：{Path(args.out_dir) / 'attribute.md'} / attribute.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
