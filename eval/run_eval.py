# -*- coding: utf-8 -*-
"""离线评测：跑全部用例 -> 规则判分 -> 输出 report_{round}.md。

用法：python eval/run_eval.py --round r1
判分规则：
- answerable / multi / misleading：答案必须包含全部期望关键词组（每组任一命中即可）。
- unanswerable：必须拒答（规则拒答 或 模板拒答句）。
- 另外统计 golden_docs 是否出现在 top-k 检索结果（检索命中率）。
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import config  # noqa: E402
from rag.pipeline import answer, get_retriever  # noqa: E402

CAT_NAMES = {
    "answerable": "A 单点可答",
    "multi": "B 多条件/计算",
    "unanswerable": "C 资料无依据（应拒答）",
    "misleading": "D 错误前提（应纠正）",
}


def norm(s):
    return re.sub(r"\s+", "", s or "").lower()


def match_all(text, groups):
    t = norm(text)
    for g in groups:
        if not any(norm(k) in t for k in g):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r1")
    ap.add_argument("--out", default="")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    args = ap.parse_args()

    items = [json.loads(l) for l in (ROOT / args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    r = get_retriever()

    rows = []
    t0 = time.time()
    for it in items:
        s = time.time()
        res = answer(it["question"], retriever=r)
        cost = time.time() - s
        cat = it["category"]
        if cat == "unanswerable":
            ok = bool(res["refused"])
            why = "" if ok else "未拒答"
        else:
            ok = match_all(res["answer"], it["expected"])
            why = "" if ok else "缺少期望要点"
        hit = None
        if it.get("golden_docs"):
            hit = any(h["doc_id"] in it["golden_docs"] for h in res["sources"])
        rows.append({
            "id": it["id"], "category": cat, "question": it["question"], "ok": ok, "why": why,
            "hit": hit, "top_score": res["top_score"], "refused": res["refused"],
            "answer": res["answer"], "sources": [f"{h['doc_id']}·{h['section']}" for h in res["sources"]],
            "seconds": round(cost, 2),
        })
    total_sec = time.time() - t0

    out_json = ROOT / "eval" / f"result_{args.round}.jsonl"
    out_json.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")

    lines = [
        f"# 评测报告 · {args.round}",
        "",
        f"- 模式：{r.mode}｜生成模型：{config.CHAT_MODEL if r.mode == 'vector' else '（离线摘录，无 LLM）'}｜向量模型：{config.EMBED_MODEL}",
        f"- 参数：CHUNK_MODE={config.CHUNK_MODE}｜CHUNK_SIZE={config.CHUNK_SIZE}｜OVERLAP={config.CHUNK_OVERLAP}｜TOP_K={config.TOP_K}｜SCORE_THRESHOLD={config.SCORE_THRESHOLD}｜BM25_THRESHOLD={config.BM25_THRESHOLD}",
        f"- 用例数：{len(rows)}｜用时：{total_sec:.1f}s",
        "",
        "## 汇总",
        "",
        "| 类别 | 用例数 | 通过 | 通过率 |",
        "|---|---|---|---|",
    ]
    for cat in ["answerable", "multi", "unanswerable", "misleading"]:
        sub = [x for x in rows if x["category"] == cat]
        p = sum(1 for x in sub if x["ok"])
        lines.append(f"| {CAT_NAMES[cat]} | {len(sub)} | {p} | {p / max(len(sub), 1) * 100:.1f}% |")
    p_all = sum(1 for x in rows if x["ok"])
    lines.append(f"| **合计** | **{len(rows)}** | **{p_all}** | **{p_all / max(len(rows), 1) * 100:.1f}%** |")

    hit_rows = [x for x in rows if x["hit"] is not None]
    if hit_rows:
        hp = sum(1 for x in hit_rows if x["hit"])
        lines += ["", f"- 检索命中率（golden doc 在 top-{config.TOP_K} 内）：{hp}/{len(hit_rows)} = {hp / len(hit_rows) * 100:.1f}%"]

    fails = [x for x in rows if not x["ok"]]
    lines += ["", f"## 失败用例（{len(fails)}）", ""]
    if not fails:
        lines.append("无")
    for x in fails:
        lines += [
            f"### {x['id']}（{x['category']}）{x['question']}",
            f"- 原因：{x['why']}｜top_score={x['top_score']}｜检索：{', '.join(x['sources'])}",
            f"- 回答：{x['answer'][:300].replace(chr(10), ' ')}",
            "",
        ]

    lines += ["", "## 明细", "", "| ID | 类别 | 通过 | 检索命中 | top_score | 回答摘要 |", "|---|---|---|---|---|---|"]
    for x in rows:
        ans = x["answer"][:60].replace("|", "/").replace("\n", " ")
        lines.append(f"| {x['id']} | {x['category']} | {'✅' if x['ok'] else '❌'} | {x['hit'] if x['hit'] is not None else '-'} | {x['top_score']} | {ans} |")

    report = ROOT / "eval" / f"report_{args.round}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[{r.mode}] 总通过率 {p_all}/{len(rows)} = {p_all / len(rows) * 100:.1f}%")
    for cat in ["answerable", "multi", "unanswerable", "misleading"]:
        sub = [x for x in rows if x["category"] == cat]
        p = sum(1 for x in sub if x["ok"])
        print(f"  {cat}: {p}/{len(sub)}")
    print("失败：", [x["id"] for x in fails])
    print("报告：", report)


if __name__ == "__main__":
    main()
