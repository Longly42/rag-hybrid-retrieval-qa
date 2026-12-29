"""多 Agent 对照评测：120 题跑完整 Planner → Retriever → Executor → Critic 闭环（step16）。

为什么判分口径要照抄 eval_gen.py，而不是另起一套：
    这张表要回答的是「多 Agent 比单 Agent 基线好还是差」，不是「谁的定义更宽松」。
    所以引用命中（chunk 级 / 节级）、引用合法率、正样本拒答拆真误拒 / 检索无 gold、
    负样本拒答，全按 eval_gen 的算法来；新增的只有过程指标（轮数、返工率、
    LLM 调用次数、耗时）。基线数字是 2026-12-04 qwen4-max rrf_rerank 那一组，
    写死在 BASELINE_SINGLE 里，对照表里逐项列出涨跌。

和 eval_gen 的字段对应：
    ok       引用的块里有 gold            -> AgentResult.citations ∩ gold
    sec_ok   引用的块与 gold 同一小节      -> 同 eval_gen 的 sec_of
    ret_ok   检索候选池里有 gold           -> AgentResult.pool.chunk_ids ∩ gold
    bad      最终草稿里编造的 [n] 个数      -> 轨迹里最后一轮 executor 事件的 invalid
    refused  是否拒答                      -> AgentResult.refused
    err      生成失败（非拒答）             -> AgentResult.error

为什么 ret_ok 看的是证据池而不是「每条检索式的原始 top-k」：
    池子是去重 + 上限 8 条之后真正交给 Executor 的候选；它包含 gold 才说明
    「模型该答没答」是模型/prompt 的问题。单 Agent 的 hits 也是拼装前 top-k，
    两者语义一致（都是「模型有机会看到的材料」）。

为什么续跑要按 qid 落盘：
    120 题的多 Agent 每题 3~5 次 LLM 调用，40~80 分钟；中途额度用尽 / 断网是常态。
    每跑完一题追加一行、flush 一次；--resume 读已有 results.jsonl 跳过完成题。
    中断后同一目录续跑，最后统一出汇总。

用法（项目根目录，venv 解释器）：
    python scripts/eval_agent.py --limit 6 --only neg        # 先冒烟 6 条负样本
    python scripts/eval_agent.py --out-dir runs/agent_eval/120 --limit 20
    python scripts/eval_agent.py --out-dir runs/agent_eval/120 --resume
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import ask_agent  # noqa: E402
from scripts.eval import load_eval  # noqa: E402
from scripts.search import load_corpus  # noqa: E402

EVAL = ROOT / "data" / "eval" / "qa.jsonl"
OUT_ROOT = ROOT / "runs" / "agent_eval"
CORPUS = ROOT / "data" / "corpus.jsonl"

RESULTS_NAME = "results.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
TRACES_DIRNAME = "traces"

# 2026-12-04 单 Agent 基线（qwen4-max, rrf_rerank, temperature=0.25），来自 experiments.md。
# 只在「全集 108 正 + 12 负」时算涨跌；子集跑出来的数字在对照表里标「—」。
BASELINE_SINGLE = {
    "label": "单 Agent 基线（2026-12-04 · qwen4-max · rrf_rerank）",
    "pos": 108,
    "neg": 12,
    "citation_hit": 0.6759,
    "section_hit": 0.7778,
    "legal_rate": 0.9630,
    "neg_refuse_rate": 1.0,
    "pos_refuse": 12,
    "wrong_refuse": 0,
    "errors": 0,
    "latency_median_ms": 8463,
    "tokens_median": 1650,
    "llm_calls": "1 次/题",
}


# ---------------- 单题记录 ----------------
def _last_executor_event(events: list[dict]) -> dict | None:
    found = None
    for ev in events:
        if ev.get("role") == "executor":
            found = ev
    return found


def build_row(item: dict, result, sec_of: dict[str, tuple[str, str]]) -> dict:
    """把一次 AgentResult 转成一行可落盘、可重算的逐题明细（字段对齐 eval_gen）。"""
    gold = set(item.get("relevant") or [])
    cited = set(result.citations or [])
    gold_secs = {sec_of[g] for g in gold if g in sec_of}
    cited_secs = {sec_of[c] for c in cited if c in sec_of}
    is_neg = bool(item.get("negative"))

    events = list(result.trace.events)
    last_exec = _last_executor_event(events) or {}
    bad = len(last_exec.get("invalid") or [])
    bad_rounds = sum(1 for e in events
                     if e.get("role") == "executor" and e.get("invalid"))
    rework_rounds = sum(1 for e in events
                        if e.get("role") == "critic" and e.get("verdict") == "rework")
    pool_ids = set(result.pool.chunk_ids) if result.pool is not None else set()

    return {
        "qid": item["qid"],
        "kind": item.get("kind", ""),
        "neg": is_neg,
        "neg_type": item.get("neg_type", ""),
        "ret_ok": bool(pool_ids & gold),
        "ok": bool(cited & gold),
        "sec_ok": bool(gold_secs & cited_secs),
        "cited": sorted(cited),
        "gold": sorted(gold),
        "cites": len(result.citations or []),
        "bad": bad,
        "bad_rounds": bad_rounds,
        "refused": bool(result.refused),
        "err": result.error,
        "verdict": result.verdict,
        "rounds": result.rounds,
        "rework_rounds": rework_rounds,
        "llm_calls": result.llm_calls,
        "latency_ms": round(result.latency_ms, 1),
        "tok": int(last_exec.get("tokens") or 0),
        "plan_fallback": bool(result.plan.fallback),
        "alert": list(result.alert or []),
        "text": (result.answer or "")[:800],
    }


# ---------------- 落盘 / 续跑 ----------------
def read_rows(results_path: Path) -> list[dict]:
    rows: list[dict] = []
    if not results_path.exists():
        return rows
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


def _append_row(results_path: Path, row: dict) -> None:
    with results_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fh.flush()


# ---------------- 汇总 ----------------
def summarize(rows: list[dict]) -> dict:
    """与 eval_gen 完全一致的口径汇总正/负样本 + 多 Agent 过程指标。"""
    n = len(rows)
    pos = [r for r in rows if not r["neg"]]
    neg = [r for r in rows if r["neg"]]

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    summary: dict = {
        "n": n,
        "n_pos": len(pos),
        "n_neg": len(neg),
        "errors": sum(1 for r in rows if r["err"]),
        "latency_median_ms": round(statistics.median([r["latency_ms"] for r in rows]), 1) if rows else None,
        "tok_median": round(statistics.median([r["tok"] for r in rows]), 0) if rows else None,
        "avg_rounds": round(statistics.fmean(r["rounds"] for r in rows), 2) if rows else None,
        "avg_llm_calls": round(statistics.fmean(r["llm_calls"] for r in rows), 2) if rows else None,
        "rework_task_rate": _rate(sum(1 for r in rows if r["rework_rounds"] > 0), n),
        "avg_rework_rounds": round(statistics.fmean(r["rework_rounds"] for r in rows), 2) if rows else None,
        "plan_fallback": sum(1 for r in rows if r["plan_fallback"]),
        "verdicts": {},
        "exhausted": sum(1 for r in rows if r["verdict"] == "exhausted"),
        "by_kind": {},
    }
    for v in ("pass", "refuse", "exhausted"):
        summary["verdicts"][v] = sum(1 for r in rows if r["verdict"] == v)

    if pos:
        p = len(pos)
        ok = sum(1 for r in pos if r["ok"])
        sec_ok = sum(1 for r in pos if r["sec_ok"])
        legal = sum(1 for r in pos if r["bad"] == 0)
        refused_pos = [r for r in pos if r["refused"]]
        wrong = [r for r in refused_pos if r["ret_ok"]]
        nocon = [r for r in refused_pos if not r["ret_ok"]]
        summary["pos"] = {
            "n": p,
            "ok": ok, "citation_hit": _rate(ok, p),
            "sec_ok": sec_ok, "section_hit": _rate(sec_ok, p),
            "legal": legal, "legal_rate": _rate(legal, p),
            "refused": len(refused_pos),
            "wrong_refuse": len(wrong),
            "wrong_refuse_qids": [r["qid"] for r in wrong],
            "no_context_refuse": len(nocon),
            "no_context_qids": [r["qid"] for r in nocon],
            "bad_citation_tasks": [r["qid"] for r in pos if r["bad"] > 0],
        }
        by_kind: dict[str, dict] = {}
        for r in pos:
            g = by_kind.setdefault(r["kind"] or "(none)", {"n": 0, "ok": 0, "sec_ok": 0, "legal": 0})
            g["n"] += 1
            g["ok"] += int(r["ok"])
            g["sec_ok"] += int(r["sec_ok"])
            g["legal"] += int(r["bad"] == 0)
        for g in by_kind.values():
            g["citation_hit"] = _rate(g["ok"], g["n"])
            g["section_hit"] = _rate(g["sec_ok"], g["n"])
            g["legal_rate"] = _rate(g["legal"], g["n"])
        summary["by_kind"] = by_kind

    if neg:
        q = len(neg)
        hit_ref = sum(1 for r in neg if r["refused"])
        clean = sum(1 for r in neg if r["refused"] and r["cites"] == 0)
        hard = [r for r in neg if not r["refused"] and not r["err"]]
        errs = [r for r in neg if r["err"]]
        summary["neg"] = {
            "n": q,
            "refused": hit_ref, "refuse_rate": _rate(hit_ref, q),
            "clean_zero_cite": clean,
            "hard_answer": len(hard), "hard_qids": [r["qid"] for r in hard],
            "errors": len(errs), "error_qids": [r["qid"] for r in errs],
        }
    return summary


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _delta(agent: float | None, base: float | None) -> str:
    if agent is None or base is None:
        return "—"
    d = (agent - base) * 100
    return f"{d:+.1f} pp"


def comparison_rows(summary: dict) -> list[tuple[str, str, str, str]]:
    """(指标, 单 Agent 基线, 多 Agent, 涨跌)。只在全集口径下给涨跌，子集标不可比。"""
    pos = summary.get("pos") or {}
    neg = summary.get("neg") or {}
    full = summary["n_pos"] == BASELINE_SINGLE["pos"] and summary["n_neg"] == BASELINE_SINGLE["neg"]

    def d_full(agent_key, base_val):
        if not full:
            return "—（子集，不比较）"
        return _delta(pos.get(agent_key), base_val)

    rows = [
        ("引用命中率（chunk 级）", f"{BASELINE_SINGLE['citation_hit']:.4f}",
         f"{pos.get('citation_hit', 0):.4f}" if pos else "—",
         d_full("citation_hit", BASELINE_SINGLE["citation_hit"])),
        ("引用命中率（节级）", f"{BASELINE_SINGLE['section_hit']:.4f}",
         f"{pos.get('section_hit', 0):.4f}" if pos else "—",
         d_full("section_hit", BASELINE_SINGLE["section_hit"])),
        ("引用合法率（无编造编号）", f"{BASELINE_SINGLE['legal_rate']:.4f}",
         f"{pos.get('legal_rate', 0):.4f}" if pos else "—",
         d_full("legal_rate", BASELINE_SINGLE["legal_rate"])),
        ("负样本拒答", f"{BASELINE_SINGLE['neg']}/{BASELINE_SINGLE['neg']}",
         f"{neg.get('refused', 0)}/{neg.get('n', 0)}" if neg else "—",
         _delta(neg.get("refuse_rate"), BASELINE_SINGLE["neg_refuse_rate"]) if full else "—（子集，不比较）"),
        ("正样本拒答（真误拒 / 检索无 gold）",
         f"{BASELINE_SINGLE['pos_refuse']}（{BASELINE_SINGLE['wrong_refuse']} / {BASELINE_SINGLE['pos_refuse'] - BASELINE_SINGLE['wrong_refuse']}）",
         f"{pos.get('refused', 0)}（{pos.get('wrong_refuse', 0)} / {pos.get('no_context_refuse', 0)}）" if pos else "—",
         f"真误拒 {pos.get('wrong_refuse', 0) - BASELINE_SINGLE['wrong_refuse']:+d}" if full else "—（子集，不比较）"),
        ("生成失败", str(BASELINE_SINGLE["errors"]), str(summary.get("errors", 0)),
         f"{summary.get('errors', 0) - BASELINE_SINGLE['errors']:+d}" if full else "—（子集，不比较）"),
        ("延迟中位（ms）", str(BASELINE_SINGLE["latency_median_ms"]),
         "—" if summary.get("latency_median_ms") is None else f"{summary['latency_median_ms']:.0f}",
         (f"{summary['latency_median_ms'] - BASELINE_SINGLE['latency_median_ms']:+.0f} ms"
          if full and summary.get("latency_median_ms") is not None else "—（子集，不比较）")),
        ("prompt token 中位", str(BASELINE_SINGLE["tokens_median"]),
         "—" if summary.get("tok_median") is None else f"{summary['tok_median']:.0f}",
         (f"{summary['tok_median'] - BASELINE_SINGLE['tokens_median']:+.0f}"
          if full and summary.get("tok_median") is not None else "—（子集，不比较）")),
        ("LLM 调用/题", BASELINE_SINGLE["llm_calls"],
         "—" if summary.get("avg_llm_calls") is None else f"{summary['avg_llm_calls']:.2f} 次",
         "—"),
    ]
    return rows


def render_summary(summary: dict, *, out_dir: Path) -> str:
    lines: list[str] = []
    lines.append("# 多 Agent 对照评测（step16 口径）")
    lines.append("")
    lines.append(f"- 结果目录：`{out_dir}`")
    lines.append(f"- 完成 {summary['n']} 题（正样本 {summary['n_pos']} / 负样本 {summary['n_neg']}）· "
                 f"生成失败 {summary['errors']} 题")
    lines.append(f"- 对照对象：{BASELINE_SINGLE['label']}")
    lines.append("")
    lines.append("## 对照表")
    lines.append("")
    lines.append("| 指标 | 单 Agent 基线 | 多 Agent | 涨跌 |")
    lines.append("| --- | --- | --- | --- |")
    for name, base, agent, delta in comparison_rows(summary):
        lines.append(f"| {name} | {base} | {agent} | {delta} |")
    lines.append("")
    lines.append("口径说明：引用命中/合法率/拒答口径与 `scripts/eval_gen.py` 一致；"
                 "子集运行（`--limit` / `--only`）时涨跌列标「—（子集，不比较）」，"
                 "只有 108 正 + 12 负全集才与 2026-12-04 基线逐项比较。")
    lines.append("")

    pos = summary.get("pos") or {}
    if pos:
        lines.append("## 正样本明细")
        lines.append("")
        lines.append(f"- 引用命中（chunk）：**{pos['citation_hit']:.4f}**（{pos['ok']}/{pos['n']}）")
        lines.append(f"- 引用命中（节级）：{pos['section_hit']:.4f}（{pos['sec_ok']}/{pos['n']}）")
        lines.append(f"- 引用合法率：{pos['legal_rate']:.4f}（{pos['legal']}/{pos['n']}）"
                     + (f"；编造编号的题：{', '.join(pos['bad_citation_tasks'])}" if pos["bad_citation_tasks"] else ""))
        lines.append(f"- 拒答：{pos['refused']}/{pos['n']}（真误拒 {pos['wrong_refuse']}：{', '.join(pos['wrong_refuse_qids']) or '无'}；"
                     f"检索无 gold 故拒答正确 {pos['no_context_refuse']}：{', '.join(pos['no_context_qids']) or '无'}）")
        lines.append("")
        lines.append("### 按 kind（正样本，chunk 级 / 节级引用命中 / 合法率）")
        lines.append("")
        lines.append("| kind | 题数 | chunk 命中 | 节级命中 | 合法率 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for kind, g in sorted(summary["by_kind"].items()):
            lines.append(f"| {kind} | {g['n']} | {g['citation_hit']:.3f} | {g['section_hit']:.3f} | {g['legal_rate']:.3f} |")
        lines.append("")

    neg = summary.get("neg") or {}
    if neg:
        lines.append("## 负样本明细")
        lines.append("")
        lines.append(f"- 拒答：{neg['refused']}/{neg['n']}（{_pct(neg['refuse_rate'])}）· 其中零引用 {neg['clean_zero_cite']}/{neg['n']}")
        lines.append(f"- 硬答：{neg['hard_answer']}" + (f"：{', '.join(neg['hard_qids'])}" if neg["hard_qids"] else ""))
        lines.append(f"- 生成失败：{neg['errors']}" + (f"：{', '.join(neg['error_qids'])}" if neg["error_qids"] else ""))
        lines.append("")

    lines.append("## 过程指标（多 Agent 特有）")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 平均 Executor 轮数 | {summary['avg_rounds']} |")
    lines.append(f"| 发生过返工的题占比 | {_pct(summary['rework_task_rate'])} |")
    lines.append(f"| 平均返工轮数 | {summary['avg_rework_rounds']} |")
    lines.append(f"| 平均 LLM 调用次数 | {summary['avg_llm_calls']} |")
    lines.append(f"| verdict 分布 | pass {summary['verdicts']['pass']} / refuse {summary['verdicts']['refuse']} / "
                 f"exhausted {summary['verdicts']['exhausted']} |")
    lines.append(f"| Planner fallback | {summary['plan_fallback']} 题 |")
    lines.append(f"| 超轮仍有遗留问题（exhausted） | {summary['exhausted']} 题 |")
    lines.append(f"| 端到端耗时中位 | {summary['latency_median_ms']} ms |")
    lines.append(f"| prompt token 中位 | {summary['tok_median']} |")
    lines.append("")
    return "\n".join(lines)


def print_summary(summary: dict, out_dir: Path, rows: list[dict]) -> None:
    pos = summary.get("pos") or {}
    neg = summary.get("neg") or {}
    print("\n" + "=" * 72)
    print(f"多 Agent 对照评测：{summary['n']} 题（正 {summary['n_pos']} / 负 {summary['n_neg']}）")
    print(f"结果目录：{out_dir}")
    print("-" * 72)
    if pos:
        print(f"引用命中率   {pos['citation_hit']:.4f}   （{pos['ok']}/{pos['n']} 题：引用的块里含 gold）")
        print(f"节级引用命中 {pos['section_hit']:.4f}   （{pos['sec_ok']}/{pos['n']} 题）")
        print(f"引用合法率   {pos['legal_rate']:.4f}   （{pos['legal']}/{pos['n']} 题没有编造编号）")
        print(f"正样本拒答   {pos['refused']}/{pos['n']}（真误拒 {pos['wrong_refuse']}"
              + (f"：{' '.join(pos['wrong_refuse_qids'])}" if pos["wrong_refuse_qids"] else "")
              + f" / 检索无 gold 故拒答正确 {pos['no_context_refuse']}"
              + (f"：{' '.join(pos['no_context_qids'])}" if pos["no_context_qids"] else "") + "）")
    if neg:
        print(f"负样本拒答   {neg['refused']}/{neg['n']}（{neg['refuse_rate']:.4f}）"
              f" 其中零引用 {neg['clean_zero_cite']}/{neg['n']}")
        if neg["hard_answer"]:
            print(f"  ⚠ 硬答 {neg['hard_answer']}/{neg['n']}：{' '.join(neg['hard_qids'])}")
        if neg["errors"]:
            print(f"  ✗ 生成失败 {neg['errors']}：{' '.join(neg['error_qids'])}")
    print("-" * 72)
    print(f"过程：平均轮数 {summary['avg_rounds']} · 返工题占比 {_pct(summary['rework_task_rate'])} · "
          f"平均 LLM {summary['avg_llm_calls']} 次 · fallback {summary['plan_fallback']}")
    print(f"      verdict pass {summary['verdicts']['pass']} / refuse {summary['verdicts']['refuse']} / "
          f"exhausted {summary['verdicts']['exhausted']} · 生成失败 {summary['errors']}")
    print(f"      耗时中位 {summary['latency_median_ms']} ms · prompt token 中位 {summary['tok_median']}")
    print("-" * 72)
    print(f"{'指标':<24}{'单Agent基线':>14}{'多Agent':>14}{'涨跌':>20}")
    for name, base, agent, delta in comparison_rows(summary):
        print(f"{name:<24}{base:>14}{agent:>14}{delta:>20}")
    print("=" * 72)
    print(f"明细：{out_dir / SUMMARY_MD}")


# ---------------- 主流程 ----------------
def run_eval(
    items: list[dict],
    stack,
    sec_of: dict[str, tuple[str, str]],
    out_dir: Path,
    *,
    resume: bool = False,
) -> list[dict]:
    """逐题跑并落盘，支持按 qid 续跑。返回本次结束后的全部 rows。"""
    results_path = out_dir / RESULTS_NAME
    traces_dir = out_dir / TRACES_DIRNAME
    done_rows = read_rows(results_path) if resume else []
    if resume and not out_dir.exists():
        raise FileNotFoundError(f"--resume 需要已存在的结果目录：{out_dir}")
    done = {r["qid"] for r in done_rows}
    rows = list(done_rows)
    if resume:
        print(f"续跑：已有 {len(done)} 题，跳过；剩余 {sum(1 for it in items if it['qid'] not in done)} 题")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path.unlink(missing_ok=True)
        if traces_dir.exists():
            for f in traces_dir.glob("*.jsonl"):
                f.unlink()
    traces_dir.mkdir(parents=True, exist_ok=True)

    todo = [it for it in items if it["qid"] not in done]
    for idx, it in enumerate(todo, 1):
        t0 = time.perf_counter()
        trace_path = traces_dir / f"{it['qid']}.jsonl"
        try:
            result = stack.orchestrator.run(it["query"], trace_path=str(trace_path))
            row = build_row(it, result, sec_of)
        except Exception as exc:  # 单题崩了不拖垮整批；记一条失败行，续跑可从下一题继续
            row = {
                "qid": it["qid"], "kind": it.get("kind", ""), "neg": bool(it.get("negative")),
                "neg_type": it.get("neg_type", ""), "ret_ok": False, "ok": False, "sec_ok": False,
                "cited": [], "gold": sorted(it.get("relevant") or []), "cites": 0, "bad": 0,
                "bad_rounds": 0, "refused": False, "err": f"{type(exc).__name__}: {exc}",
                "verdict": "crash", "rounds": 0, "rework_rounds": 0, "llm_calls": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "tok": 0,
                "plan_fallback": False, "alert": [], "text": "",
            }
        _append_row(results_path, row)
        rows.append(row)

        if row["neg"]:
            flag = "拒答" if row["refused"] else ("失败" if row["err"] else "硬答")
        else:
            flag = "命中" if row["ok"] else ("节中" if row["sec_ok"] else "未中")
        print(f"[{idx}/{len(todo)}] {row['qid']}  {row['kind']:10s} {flag}  "
              f"引用{row['cites']} 非法{row['bad']} r{row['rounds']} llm{row['llm_calls']} "
              f"{row['latency_ms']:.0f}ms" + (f" [ERR]" if row["err"] else ""), flush=True)

    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多 Agent 120 题对照评测（vs 单 Agent 基线）")
    ap.add_argument("--eval", default=str(EVAL), help="评测集 jsonl（默认 120 题）")
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（试跑用）")
    ap.add_argument("--only", choices=("all", "pos", "neg"), default="all")
    ap.add_argument("--max-rounds", type=int, default=2, help="Executor/Critic 最大轮数")
    ap.add_argument("-k", type=int, default=5, help="每条检索式取前 k 条")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000, help="prompt token 预算")
    ap.add_argument("--rewrite", type=int, default=0)
    ap.add_argument("--out-dir", default="", help="结果目录（默认 runs/agent_eval/<时间戳>）")
    ap.add_argument("--resume", action="store_true", help="在同一 --out-dir 上续跑，跳过已完成 qid")
    args = ap.parse_args(argv)

    items = load_eval(Path(args.eval))
    if args.only == "pos":
        items = [it for it in items if not it.get("negative")]
    elif args.only == "neg":
        items = [it for it in items if it.get("negative")]
    if args.limit:
        items = items[:args.limit]

    out_dir = Path(args.out_dir) if args.out_dir else OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.resume and not out_dir.exists():
        print(f"[error] --resume 的目录不存在：{out_dir}", file=sys.stderr)
        return 1

    # 节级口径与 eval_gen 相同：同一小节（doc_id + title_path）算命中
    rows_corpus = load_corpus(CORPUS)
    sec_of = {r["chunk_id"]: (r["doc_id"], r.get("title_path", "")) for r in rows_corpus}
    print(f"组装多 Agent 链路（{args.mode}）…")
    stack = ask_agent.build_stack(mode=args.mode, k=args.k, n=args.n, budget=args.budget,
                                  max_rounds=args.max_rounds, rewrite=args.rewrite)

    rows = run_eval(items, stack, sec_of, out_dir, resume=args.resume)
    # 汇总只统计本次选中的题（续跑时 items 是同一批，限 `--only` 时不会把别的题混进来）
    wanted = {it["qid"] for it in items}
    rows = [r for r in rows if r["qid"] in wanted]

    summary = summarize(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / SUMMARY_JSON).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (out_dir / SUMMARY_MD).write_text(render_summary(summary, out_dir=out_dir), encoding="utf-8")
    print_summary(summary, out_dir, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
