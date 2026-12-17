# -*- coding: utf-8 -*-
import streamlit as st

from rag import config
from rag.pipeline import answer, get_retriever

st.set_page_config(page_title="云帆科技 · 制度知识库助手", layout="centered")
st.title("云帆科技 · 制度知识库助手")

r = get_retriever()
badge = "向量检索 · LLM 生成" if r.mode == "vector" else "BM25 检索 · 离线摘录（未配置 API Key）"
st.caption(f"当前模式：{badge}｜阈值 {r.threshold}｜Top-K {config.TOP_K}｜切块 {config.CHUNK_SIZE} 字符 / 重叠 {config.CHUNK_OVERLAP}")
if r.warn:
    st.warning(r.warn)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("查看引用来源"):
                for i, h in enumerate(msg["sources"]):
                    st.markdown(f"**[{i + 1}] 《{h['doc_title']}》·{h['section']}**（相似度 {h['score']}）")
                    st.text(h["text"])

q = st.chat_input("例如：年假可以结转多久？")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.spinner("检索中…"):
        res = answer(q)
    st.session_state.messages.append({
        "role": "assistant", "content": res["answer"],
        "sources": res["sources"] if not res["refused"] else [],
    })
    with st.chat_message("assistant"):
        st.write(res["answer"])
        if res["refused"]:
            st.caption("已拒答（检索置信度不足或资料中无依据）")
        elif res["sources"]:
            with st.expander("查看引用来源"):
                for i, h in enumerate(res["sources"]):
                    st.markdown(f"**[{i + 1}] 《{h['doc_title']}》·{h['section']}**（相似度 {h['score']}）")
                    st.text(h["text"])
