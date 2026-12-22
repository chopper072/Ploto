# PLOTO V7 — Retrieval Answer Engine V14
# Grounded Arabic/multilingual answer assembly over the existing MiniLM index.
# This is a retrieval layer; it does not pretend that retrieval is generative reasoning.

import re
import unicodedata
import numpy as np

_ARABIC_STOP = {
    "ما", "ماذا", "من", "في", "على", "عن", "إلى", "الى", "هو", "هي",
    "هذا", "هذه", "ذلك", "تلك", "كيف", "لماذا", "هل", "ماهي", "ماهو",
    "الذي", "التي", "مع", "أو", "و", "ثم", "أن", "إن", "كان", "تكون",
    "يكون", "هي", "هم", "هناك", "عند", "بعد", "قبل", "بين", "كل",
}

def _normalize_arabic(text):
    text = str(text).lower().replace("ـ", "")
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )
    return (text.replace("أ", "ا").replace("إ", "ا")
                .replace("آ", "ا").replace("ٱ", "ا")
                .replace("ى", "ي").replace("ؤ", "و")
                .replace("ئ", "ي"))


_NORMALIZED_ARABIC_STOP = {_normalize_arabic(word) for word in _ARABIC_STOP}


def _tokens(text):
    normalized = _normalize_arabic(text)
    words = re.findall(r"[\u0600-\u06FFa-zA-Z0-9]+", normalized)
    return {w for w in words if len(w) > 1 and w not in _NORMALIZED_ARABIC_STOP}

def _split_sentences(text):
    parts = re.split(r"(?<=[.!؟؛])\s+|\n+", str(text))
    return [re.sub(r"\s+", " ", p).strip() for p in parts if len(p.strip()) >= 35]

def ploto_retrieve_v14(
    question,
    embedding_model,
    embeddings_v2,
    chunks_v2,
    top_k=4,
    candidate_k=40,
    min_similarity=0.28,
    duplicate_threshold=0.90,
):
    """Return ranked evidence sentences; empty means evidence was insufficient."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("يجب إدخال سؤال غير فارغ.")
    matrix = np.asarray(embeddings_v2)
    if matrix.ndim != 2 or len(chunks_v2) != matrix.shape[0]:
        raise ValueError("فهرس المعرفة غير متطابق: عدد المقاطع والمتجهات مختلف.")
    if matrix.shape[0] == 0:
        return []

    qv = np.asarray(
        embedding_model.encode(
            [question.strip()], normalize_embeddings=True, convert_to_numpy=True
        )[0],
        dtype=np.float32,
    )
    if qv.ndim != 1 or qv.shape[0] != matrix.shape[1]:
        raise ValueError("أبعاد تمثيل السؤال لا تطابق أبعاد فهرس المعرفة.")

    similarities = matrix @ qv
    count = min(max(1, int(candidate_k)), len(similarities))
    candidate_ids = np.argpartition(similarities, -count)[-count:]
    q_terms = _tokens(question)
    candidates, seen = [], set()

    for chunk_id in candidate_ids:
        chunk = chunks_v2[int(chunk_id)]
        title = str(chunk.get("title", "")).strip()
        for sentence in _split_sentences(chunk.get("text", "")):
            normalized = sentence.casefold()
            if normalized in seen:
                continue
            seen.add(normalized)
            terms = _tokens(title + " " + sentence)
            overlap = len(q_terms & terms) / max(1, len(q_terms))
            sim = float(similarities[int(chunk_id)])
            # Lexical overlap is a small reranking signal, never a substitute for semantics.
            score = sim + min(overlap, 1.0) * 0.045
            if sim >= min_similarity:
                candidates.append({
                    "title": title,
                    "text": sentence,
                    "score": score,
                    "similarity": sim,
                    "overlap": overlap,
                })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    selected, selected_vectors = [], []
    for item in candidates:
        if len(selected) >= max(1, int(top_k)):
            break
        # Compare against already selected sentence vectors through their source chunk.
        # Sentence-level vectors are not stored, so normalized text similarity is used
        # as a conservative duplicate guard.
        words = _tokens(item["text"])
        duplicate = False
        for old in selected:
            old_words = _tokens(old["text"])
            union = words | old_words
            if union and len(words & old_words) / len(union) >= duplicate_threshold:
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(item)

    return selected


def ploto_answer_v14(
    question,
    embedding_model,
    embeddings_v2,
    chunks_v2,
    top_k=4,
    min_similarity=0.28,
):
    """Create a concise source-grounded answer and expose its evidence list."""
    evidence = ploto_retrieve_v14(
        question, embedding_model, embeddings_v2, chunks_v2,
        top_k=top_k, min_similarity=min_similarity,
    )
    if not evidence:
        return {
            "answer": "لم أعثر في قاعدة المعرفة الحالية على معلومات كافية للإجابة بثقة.",
            "evidence": [],
            "grounded": False,
        }

    paragraphs = []
    for item in evidence:
        sentence = item["text"]
        if sentence not in paragraphs:
            paragraphs.append(sentence)
    answer = " ".join(paragraphs)
    return {"answer": answer, "evidence": evidence, "grounded": True}
