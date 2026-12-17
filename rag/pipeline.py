# -*- coding: utf-8 -*-
"""RAG 问答管线：切块 -> 检索 -> 阈值拒答 -> 生成（强制引用）。

设计原则：
1. 拒答有两道闸：检索得分低于阈值时规则直接拒答（不调用模型）；模型侧再要求“无依据不答”。
2. 所有生成结论必须带 [n] 引用，界面展示对应原文块，用户可核对。
3. 无 API Key 时自动降级为 BM25 检索 + 原文摘录，保证离线可演示。
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import config

ROOT = config.ROOT
CORPUS_DIR = ROOT / "docs_corpus"
INDEX_DIR = ROOT / "index"

REFUSAL_TEXT = "知识库中没有找到相关规定，建议咨询 HR 或 IT 支持。"
REFUSAL_MARKERS = ("没有找到", "没有相关", "未提及", "无法回答", "没有提及", "建议咨询")

SYSTEM_PROMPT = """你是企业内部制度知识库助手。你只能依据【参考资料】回答问题，不得使用资料以外的知识。

规则：
1. 每条结论后面用 [编号] 标注出处，编号对应参考资料。
2. 如果参考资料中没有直接依据，只回答："知识库中没有找到相关规定，建议咨询 HR 或 IT 支持。"，不得猜测。
3. 不得编造条款、金额、天数、日期、比例。
4. 如果参考资料之间互相矛盾，指出矛盾并分别标注出处。
5. 如果用户问题中的前提与资料不符，先纠正前提，再给出正确依据。
6. 只陈述资料里明确写出的内容，不要补充资料没写明的流程、层级或环节（例如资料只说某档需某角色审批，就不要说成多级审批）。
7. 用户限定了条件（如城市、天数、身份）时，只按该条件作答，不要罗列其他情形。
8. 回答简洁，先给结论再给依据。
9. 用户用"对吧/对吗/是吗/吧"等口吻复述制度条款时，先对照参考资料逐条核对：若与资料不符，必须明确回答"不对"，并引用资料给出正确说法；不得因为用户的说法在资料里找不到就回答"没有找到相关规定"。"""


# ---------- 语料与切块 ----------

def load_docs():
    docs = []
    for p in sorted(CORPUS_DIR.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else p.stem
        docs.append({"id": p.stem, "title": title, "text": text})
    return docs


def split_sections(text):
    parts = re.split(r"^##\s+", text, flags=re.M)
    out = []
    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        out.append((lines[0].strip(), "\n".join(lines[1:]).strip()))
    return out


def chunk_text(text, size, overlap):
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def build_chunks():
    chunks = []
    for d in load_docs():
        if config.CHUNK_MODE == "fixed":
            # 对照组：不按小节，整篇按固定字数窗口切
            for i, piece in enumerate(chunk_text(d["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                chunks.append({
                    "chunk_id": f"{d['id']}#fixed#{i}", "doc_id": d["id"],
                    "doc_title": d["title"], "section": f"第{i + 1}块", "text": piece,
                })
            continue
        for sec_title, body in split_sections(d["text"]):
            for i, piece in enumerate(chunk_text(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                chunks.append({
                    "chunk_id": f"{d['id']}#{sec_title}#{i}",
                    "doc_id": d["id"],
                    "doc_title": d["title"],
                    "section": sec_title,
                    "text": piece,
                })
    return chunks


# ---------- BM25（离线降级用；字符二元组，适配中文） ----------

def _bigrams(s):
    s = re.sub(r"\s+", "", s)
    return [s[i:i + 2] for i in range(len(s) - 1)] or [s]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.tfs = [Counter(_bigrams(t)) for t in texts]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.n = len(texts)
        self.avgdl = sum(self.lens) / max(self.n, 1)
        self.df = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())
        self.k1, self.b = k1, b

    def score(self, query, idx):
        tf, dl = self.tfs[idx], self.lens[idx]
        s = 0.0
        for w in _bigrams(query):
            if w not in tf:
                continue
            idf = math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
            s += idf * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


# ---------- 向量与检索 ----------

def _client():
    from openai import OpenAI
    return OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)


def _embed_client():
    from openai import OpenAI
    return OpenAI(api_key=config.EMBED_API_KEY, base_url=config.EMBED_BASE_URL)


def embed(texts):
    out = []
    cli = _embed_client()
    for i in range(0, len(texts), 10):  # DashScope 批量上限 10
        resp = cli.embeddings.create(model=config.EMBED_MODEL, input=texts[i:i + 10])
        out.extend([d.embedding for d in sorted(resp.data, key=lambda x: x.index)])
    return np.array(out, dtype="float32")


def _fingerprint(chunks):
    import hashlib
    raw = json.dumps([c["chunk_id"] + c["text"] for c in chunks] + [config.EMBED_MODEL, config.CHUNK_MODE], ensure_ascii=False)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


class Retriever:
    def __init__(self):
        self.chunks = build_chunks()
        self.mode = "bm25"
        self.warn = ""
        self.vectors = None
        self.bm25 = None
        if config.API_KEY:
            try:
                self._ensure_vectors()
                self.mode = "vector"
            except Exception as e:  # noqa: BLE001
                self.warn = f"向量索引不可用，已降级为 BM25：{e}"
        if self.mode == "bm25":
            texts = [c["doc_title"] + " " + c["section"] + " " + c["text"] for c in self.chunks]
            self.bm25 = BM25(texts)

    def _ensure_vectors(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        state_path = INDEX_DIR / "state.json"
        fp = _fingerprint(self.chunks)
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint") == fp:
                self.vectors = np.array(state["vectors"], dtype="float32")
                return
        texts = [c["doc_title"] + " " + c["section"] + " " + c["text"] for c in self.chunks]
        vecs = embed(texts)
        state_path.write_text(
            json.dumps({"fingerprint": fp, "vectors": vecs.tolist()}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.vectors = vecs

    def search(self, query, k=None):
        k = k or config.TOP_K
        hits = []
        if self.mode == "vector":
            qv = embed([query])[0]
            norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(qv)
            sims = (self.vectors @ qv) / np.maximum(norms, 1e-8)
            idx = np.argsort(-sims)[:k]
            for i in idx:
                hits.append({**self.chunks[int(i)], "score": round(float(sims[i]), 4)})
        else:
            scores = [self.bm25.score(query, i) for i in range(len(self.chunks))]
            for i in sorted(range(len(scores)), key=lambda x: -scores[x])[:k]:
                hits.append({**self.chunks[i], "score": round(float(scores[i]), 4)})
        return hits

    @property
    def threshold(self):
        return config.SCORE_THRESHOLD if self.mode == "vector" else config.BM25_THRESHOLD


_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


# ---------- 生成 ----------

def generate(question, hits):
    ctx = "\n\n".join(
        f"[{i + 1}] 《{h['doc_title']}》·{h['section']}\n{h['text']}" for i, h in enumerate(hits)
    )
    user = f"【参考资料】\n{ctx}\n\n【问题】\n{question}"
    resp = _client().chat.completions.create(
        model=config.CHAT_MODEL,
        temperature=0.1,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content.strip()


def is_refusal(text):
    return any(m in text for m in REFUSAL_MARKERS)


def answer(question, retriever=None, top_k=None):
    r = retriever or get_retriever()
    hits = r.search(question, top_k)
    top = hits[0]["score"] if hits else 0.0

    # 第一道闸：检索没把握 -> 规则拒答，不调用模型
    if not hits or top < r.threshold:
        return {
            "answer": REFUSAL_TEXT, "refused": True, "refused_by": "retrieval_threshold",
            "sources": hits, "mode": r.mode, "top_score": top,
        }

    # 离线降级：无 Key 时只摘录最相关条款
    if not config.API_KEY or r.mode != "vector":
        best = hits[0]
        text = f"（离线摘录模式）《{best['doc_title']}》·{best['section']}：\n{best['text']}"
        return {
            "answer": text, "refused": False, "refused_by": "", "sources": hits,
            "mode": r.mode, "top_score": top,
        }

    text = generate(question, hits)
    refused = is_refusal(text)
    return {
        "answer": text, "refused": refused,
        "refused_by": "llm" if refused and top >= r.threshold else "",
        "sources": hits, "mode": r.mode, "top_score": top,
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "年假可以结转多久？"
    res = answer(q)
    print(f"[mode={res['mode']} top_score={res['top_score']} refused={res['refused']}]")
    print(res["answer"])
    for i, h in enumerate(res["sources"]):
        print(f"  [{i + 1}] {h['score']} 《{h['doc_title']}》·{h['section']}")
