"""Strict sentence-level relevance filtering for PLOTO's SQLite knowledge index."""
import re
import unicodedata


_STOP = {
    "ما", "ماذا", "من", "في", "على", "عن", "الى", "إلى", "هو", "هي",
    "هذا", "هذه", "كيف", "لماذا", "هل", "الذي", "التي", "مع", "و", "ثم",
    "the", "is", "are", "what", "why", "how", "and", "of", "to", "in",
}


def terms(text):
    normalized = str(text).lower().replace("ـ", "")
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    normalized = "".join(c for c in normalized if not unicodedata.category(c).startswith("P"))
    normalized = (normalized.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
                  .replace("ٱ", "ا").replace("ى", "ي").replace("ؤ", "و")
                  .replace("ئ", "ي"))
    return list(dict.fromkeys(
        word for word in re.findall(r"[\u0600-\u06FFa-zA-Z0-9]+", normalized)
        if len(word) > 1 and word not in _STOP
    ))


def knowledge_answer(knowledge_db, question):
    query_terms = set(terms(question))
    if not query_terms:
        return {"answer": "", "evidence": [], "grounded": False}

    match_query = " OR ".join(
        '"' + term.replace('"', '""') + '"' for term in sorted(query_terms)[:12]
    )
    rows = knowledge_db.execute(
        "SELECT title, text, bm25(knowledge) AS rank FROM knowledge "
        "WHERE knowledge MATCH ? ORDER BY rank LIMIT 12",
        (match_query,),
    ).fetchall()

    # Some SQLite FTS builds tokenize Arabic clitics differently. If FTS
    # returns no candidates, use a bounded literal fallback before abstaining.
    if not rows:
        like_clauses = []
        params = []
        for term in sorted(query_terms)[:4]:
            like_clauses.append("text LIKE ?")
            params.append("%" + term + "%")
        if like_clauses:
            rows = knowledge_db.execute(
                "SELECT title, text, 0.0 AS rank FROM knowledge WHERE "
                + " OR ".join(like_clauses) + " LIMIT 12",
                tuple(params),
            ).fetchall()

    # Multi-concept questions must be supported by the sentence itself, not
    # merely by an unrelated title elsewhere in the same long chunk.
    min_overlap = 1 if len(query_terms) == 1 else max(2, (len(query_terms) + 3) // 4)
    candidates = []
    for title, text, rank in rows:
        for sentence in re.split(r"(?<=[.!؟؛])\s+|\n+", str(text)):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if len(sentence) < 35:
                continue
            sentence_terms = set(terms(sentence))
            overlap = len(query_terms & sentence_terms)
            if overlap < min_overlap:
                continue
            coverage = overlap / max(1, len(query_terms))
            candidates.append((coverage, overlap, title, sentence))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    evidence, seen = [], set()
    for coverage, overlap, title, sentence in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        evidence.append({
            "title": title,
            "text": sentence,
            "score": overlap,
            "coverage": round(coverage, 3),
        })
        if len(evidence) >= 2:
            break

    grounded = bool(evidence)
    return {
        "answer": " ".join(item["text"] for item in evidence) if grounded else "",
        "evidence": evidence,
        "grounded": grounded,
    }
