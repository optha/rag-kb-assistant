# -*- coding: utf-8 -*-
"""阈值敏感性分析：读取 result_*.jsonl 的 top_score，看单靠相似度阈值能拦下多少应拒答、误杀多少可答题。

用法：python eval/analyze_threshold.py --round r1
产出：eval/threshold_sweep_{round}.md
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r1")
    args = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "eval" / f"result_{args.round}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    should_refuse = [x for x in rows if x["category"] == "unanswerable"]
    should_answer = [x for x in rows if x["category"] != "unanswerable"]

    lines = [
        f"# 阈值敏感性分析 · {args.round}",
        "",
        "只看检索 top-1 相似度阈值：阈值越高，越容易挡住无依据问题，但也会误拒能答的问题。",
        "",
        "| 阈值 | 规则拦下的应拒答题 | 误拒的可答题 | 仍需模型自己拒答的题 |",
        "|---|---|---|---|",
    ]
    for th in [0.45, 0.50, 0.55, 0.58, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.70, 0.75]:
        caught = [x["id"] for x in should_refuse if x["top_score"] < th]
        killed = [x["id"] for x in should_answer if x["top_score"] < th]
        lines.append(
            f"| {th} | {len(caught)}/{len(should_refuse)} {caught} | {len(killed)} {killed} | {len(should_refuse) - len(caught)} |"
        )

    lines += [
        "",
        "## 关键观察",
        "",
        f"- 可答题的最低 top_score：{min((x['top_score'], x['id']) for x in should_answer)}",
        f"- 应拒答题的最高 top_score：{max((x['top_score'], x['id']) for x in should_refuse)}",
        "- 两者区间重叠 → 单靠相似度阈值无法干净分开「没依据」和「有依据」。",
    ]
    out = ROOT / "eval" / f"threshold_sweep_{args.round}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
