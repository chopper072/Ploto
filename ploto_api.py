"""FastAPI inference service for the original PLOTO V7 model."""
import os
import threading
import uuid
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

from ploto_brains_v1 import LinguisticBrain, ConversationBrain, KnowledgeBrain, PLOTOBrain
from ploto_answer_engine_v14 import ploto_answer_v14

ROOT = Path(os.getenv("PLOTO_MODEL_DIR", "artifacts"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_NEW_TOKENS = int(os.getenv("PLOTO_MAX_NEW_TOKENS", "120"))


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
    max_new_tokens: int = Field(default=96, ge=8, le=MAX_NEW_TOKENS)


app = FastAPI(title="PLOTO AI Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://chopper072.github.io",
        "https://chopper072.github.io/Ploto",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

model = None
tokenizer = None
embedding_model = None
embeddings = None
chunks = None
sessions: Dict[str, PLOTOBrain] = {}
sessions_lock = threading.Lock()
inference_lock = threading.Lock()


def load_runtime():
    global model, tokenizer, embedding_model, embeddings, chunks
    required = [
        ROOT / "ploto_v7_checkpoint.pt",
        ROOT / "ploto_tokenizer_v2.json",
        ROOT / "wiki_embeddings_v2.npy",
        ROOT / "wiki_chunks_v2.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("PLOTO model assets are missing: " + ", ".join(missing))

    tokenizer = Tokenizer.from_file(str(required[1]))
    checkpoint = torch.load(required[0], map_location=DEVICE, weights_only=False)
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

    embeddings = np.load(required[2], mmap_mode="r")
    import json
    chunks = json.loads(required[3].read_text(encoding="utf-8"))
    if embeddings.ndim != 2 or len(chunks) != embeddings.shape[0]:
        raise RuntimeError("Knowledge chunks and embeddings are inconsistent.")

    embedding_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device=str(DEVICE),
    )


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

    def knowledge_answer(question):
        return ploto_answer_v14(question, embedding_model, embeddings, chunks, top_k=4, min_similarity=0.28)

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
        "status": "ok" if model is not None else "loading",
        "model": "PLOTO V7",
        "brains": {
            "linguistic": model is not None,
            "conversation": model is not None,
            "knowledge": embedding_model is not None,
        },
        "device": str(DEVICE),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if model is None:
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
