"""Low-memory CPU inference API for PLOTO V7."""
import json
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from ploto_brains_v1 import LinguisticBrain, ConversationBrain, KnowledgeBrain, PLOTOBrain

MODEL_REPO_ID = os.getenv("PLOTO_MODEL_REPO_ID", "ZSeven7482/ploto-model")
MODEL_CACHE = Path(os.getenv("PLOTO_MODEL_CACHE", "/tmp/ploto-model"))
DEVICE = torch.device("cpu")
MAX_NEW_TOKENS = int(os.getenv("PLOTO_MAX_NEW_TOKENS", "96"))
torch.set_num_threads(max(1, int(os.getenv("PLOTO_CPU_THREADS", "2"))))


class PLOTO_V7(nn.Module):
    def __init__(self, vocab_size, embed_dim=384, num_heads=6, num_layers=6,
                 context_size=512, dropout=0.1):
        super().__init__()
        self.context_size = context_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_size, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, x, src_key_padding_mask=None):
        _, seq_len = x.shape
        if seq_len > self.context_size:
            x = x[:, -self.context_size:]
            seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device)
        x = self.token_embedding(x) + self.position_embedding(positions)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        x = self.transformer(x, mask=mask, src_key_padding_mask=src_key_padding_mask)
        x = self.final_norm(x)
        return F.linear(x, self.token_embedding.weight)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=128)
    max_new_tokens: int = Field(default=64, ge=8, le=MAX_NEW_TOKENS)


app = FastAPI(title="PLOTO AI Inference API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://chopper072.github.io",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

model = None
tokenizer = None
knowledge_db = None
sessions: Dict[str, PLOTOBrain] = {}
sessions_lock = threading.Lock()
inference_lock = threading.Lock()


def _download_asset(filename):
    return Path(hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=filename,
        cache_dir=str(MODEL_CACHE),
        repo_type="model",
    ))


def _build_knowledge_index(chunks_path, db_path):
    import ijson

    connection = sqlite3.connect(str(db_path), check_same_thread=False)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS knowledge USING fts5(title, text)")
    count = connection.execute("SELECT count(*) FROM knowledge").fetchone()[0]
    if count:
        return connection

    batch = []
    with chunks_path.open("rb") as stream:
        for item in ijson.items(stream, "item"):
            title = str(item.get("title", "")).strip()
            text = str(item.get("text", "")).strip()
            if title and text:
                batch.append((title, text))
            if len(batch) >= 500:
                connection.executemany("INSERT INTO knowledge(title, text) VALUES (?, ?)", batch)
                connection.commit()
                batch.clear()
    if batch:
        connection.executemany("INSERT INTO knowledge(title, text) VALUES (?, ?)", batch)
        connection.commit()
    return connection


def _terms(text):
    normalized = str(text).lower().replace("ـ", "")
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    normalized = (normalized.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
                  .replace("ٱ", "ا").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي"))
    stop = {"ما", "ماذا", "من", "في", "على", "عن", "الى", "إلى", "هو", "هي",
            "هذا", "هذه", "كيف", "لماذا", "هل", "الذي", "التي", "مع", "و", "ثم",
            "the", "is", "are", "what", "why", "how", "and", "of", "to", "in"}
    return list(dict.fromkeys(
        word for word in re.findall(r"[\u0600-\u06FFa-zA-Z0-9]+", normalized)
        if len(word) > 1 and word not in stop
    ))


def knowledge_answer(question):
    terms = _terms(question)
    if not terms:
        return {"answer": "", "evidence": [], "grounded": False}
    # FTS5 OR search tolerates different phrasing and supports Arabic and Latin terms.
    match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:12])
    rows = knowledge_db.execute(
        "SELECT title, text, bm25(knowledge) AS rank FROM knowledge "
        "WHERE knowledge MATCH ? ORDER BY rank LIMIT 8",
        (match_query,),
    ).fetchall()
    candidates = []
    query_terms = set(terms)
    # Require more than a generic one-word match for multi-concept questions.
    min_overlap = 1 if len(query_terms) <= 1 else 2
    for title, text, rank in rows:
        sentences = re.split(r"(?<=[.!؟؛])\s+|\n+", text)
        for sentence in sentences:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if len(sentence) < 35:
                continue
            overlap = len(query_terms & set(_terms(title + " " + sentence)))
            if overlap >= min_overlap:
                candidates.append((overlap, title, sentence))
    candidates.sort(key=lambda item: item[0], reverse=True)
    evidence, seen = [], set()
    for overlap, title, sentence in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        evidence.append({"title": title, "text": sentence, "score": overlap})
        if len(evidence) >= 3:
            break
    grounded = bool(evidence) and evidence[0]["score"] >= min_overlap
    answer = " ".join(item["text"] for item in evidence) if grounded else ""
    return {
        "answer": answer,
        "evidence": evidence if grounded else [],
        "grounded": grounded,
    }


def load_runtime():
    global model, tokenizer, knowledge_db
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _download_asset("ploto_v7_checkpoint.pt")
    tokenizer_path = _download_asset("ploto_tokenizer_v2.json")
    chunks_path = _download_asset("wiki_chunks_v2.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    vocab_size = int(checkpoint["vocab_size"])
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError("Tokenizer vocabulary does not match the trained checkpoint.")
    model = PLOTO_V7(
        vocab_size=vocab_size,
        embed_dim=int(checkpoint.get("embed_dim", 384)),
        context_size=int(checkpoint.get("context_size", 512)),
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    knowledge_db = _build_knowledge_index(chunks_path, MODEL_CACHE / "knowledge.sqlite3")


def make_next_token(context_ids, recent_ids):
    x = torch.tensor([context_ids[-model.context_size:]], dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        logits = model(x)[:, -1, :].float()
        if recent_ids:
            recent = torch.tensor(sorted(set(recent_ids)), dtype=torch.long, device=DEVICE)
            logits[:, recent] = torch.where(
                logits[:, recent] < 0,
                logits[:, recent] * 1.10,
                logits[:, recent] / 1.10,
            )
        logits = logits / 0.85
        values, indices = torch.topk(logits, k=min(40, logits.shape[-1]), dim=-1)
        probs = torch.softmax(values, dim=-1)
        chosen = torch.multinomial(probs, num_samples=1)
        return int(indices.gather(-1, chosen).item())


def get_session(conversation_id):
    if conversation_id:
        with sessions_lock:
            existing = sessions.get(conversation_id)
            if existing is not None:
                return conversation_id, existing
    session_id = conversation_id or str(uuid.uuid4())
    language = LinguisticBrain(tokenizer, make_next_token, max_context_tokens=model.context_size)
    conversation = ConversationBrain(max_turns=8)
    brain = PLOTOBrain(language, conversation, KnowledgeBrain(knowledge_answer))
    with sessions_lock:
        sessions[session_id] = brain
    return session_id, brain


@app.on_event("startup")
def startup():
    load_runtime()


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None and knowledge_db is not None else "loading",
        "model": "PLOTO V7",
        "brains": {
            "linguistic": model is not None,
            "conversation": model is not None,
            "knowledge": knowledge_db is not None,
        },
        "device": str(DEVICE),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if model is None or knowledge_db is None:
        raise HTTPException(status_code=503, detail="PLOTO model is not ready.")
    session_id, brain = get_session(request.conversation_id)
    try:
        with inference_lock:
            result = brain.respond(request.message, max_new_tokens=request.max_new_tokens)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PLOTO inference failed: {type(exc).__name__}") from exc
    return {
        "conversation_id": session_id,
        "answer": result["answer"],
        "route": result["route"],
        "evidence": result["evidence"],
        "model": "PLOTO V7",
    }


@app.post("/reset/{conversation_id}")
def reset(conversation_id: str):
    with sessions_lock:
        brain = sessions.pop(conversation_id, None)
    if brain is not None:
        brain.conversation.reset()
    return {"status": "reset"}
