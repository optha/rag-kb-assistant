# -*- coding: utf-8 -*-
"""集中配置：全部通过环境变量 / .env 覆盖。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=None):
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_env()

API_KEY = os.getenv("LLM_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
CHAT_MODEL = os.getenv("LLM_CHAT_MODEL", "qwen-plus").strip()
# Embedding 可单独指定（不填则复用 LLM_*，方便「智谱聊天 + 硅基向量」这类混搭）
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "").strip() or API_KEY
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "").strip() or BASE_URL
EMBED_MODEL = (os.getenv("EMBED_MODEL") or os.getenv("LLM_EMBED_MODEL", "text-embedding-v3")).strip()

CHUNK_MODE = os.getenv("CHUNK_MODE", "section").strip()  # section：按小节切；fixed：按固定长度切
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "4"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.60"))
BM25_THRESHOLD = float(os.getenv("BM25_THRESHOLD", "3.5"))
