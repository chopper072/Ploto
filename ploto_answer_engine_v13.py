# PLOTO V7 — Answer Builder V13
# Requires: embedding_model, embeddings_v2, chunks_v2
# This module ranks retrieved source sentences; it does not generate unsupported facts.

import re
import numpy as np


def _ploto_v13_intent(question):
    q = question.strip().lower()

    if any(x in q for x in ["أسباب", "سبب", "لماذا", "عوامل", "ما الذي يؤدي"]):
        return "causes"
    if any(x in q for x in ["وظيفة", "دور", "ماذا يفعل", "كيف يعمل"]):
        return "function"
    if any(x in q for x in [
        "كيف يتكون", "كيف تتكون", "كيف يحدث", "كيف تحدث",
        "كيف ينشأ", "كيف تنشأ", "تكوين", "تتشكل"
    ]):
        return "formation"
    return "general"


def ploto_build_answer_v13(
    question,
    embedding_model,
    embeddings_v2,
    chunks_v2,
    top_k=5,
    retrieval_k=45,
    min_similarity=0.36,
    duplicate_threshold=0.93
):
    """
    Build a source-grounded answer from the existing V2 semantic index.
    Returns a list of dictionaries: title, text, score, stage.
    Missing stages are left missing rather than filled with unrelated text.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("يجب إدخال سؤال غير فارغ.")

    if len(chunks_v2) != len(embeddings_v2):
        raise ValueError("عدد المقاطع لا يطابق عدد المتجهات.")

    intent = _ploto_v13_intent(question)

    if intent == "formation":
        stages = [
            {
                "name": "التبخر",
                "query": question + " تبخر الماء من البحار والمحيطات وتحوله إلى بخار",
                "required": ["التبخر", "يتبخر", "تبخر", "تبخر الماء"],
            },
            {
                "name": "التكاثف وتكوين السحب",
                "query": question + " يبرد بخار الماء ويتكاثف وتتكون السحب",
                "required": ["التكاثف", "يتكاثف", "تكاثف", "نوى التكاثف", "نقطة الندى"],
            },
            {
                "name": "تكوين قطرات الماء",
                "query": question + " تتجمع قطرات الماء وتتلامس وتندمج داخل السحب",
                "required": ["تندمج", "التلاحم", "تتصادم", "تتجمع", "قطرات الماء"],
            },
            {
                "name": "سقوط المطر",
                "query": question + " تكبر قطرات الماء وتثقل ثم تسقط على شكل مطر",
                "required": ["تسقط", "تساقط", "الهطول", "تهطل"],
            },
        ]
    elif intent == "causes":
        stages = [{
            "name": "الأسباب",
            "query": question + " الأسباب والعمليات والعوامل التي تؤدي إلى حدوث الظاهرة",
            "required": [
                "بسبب", "نتيجة", "ينشأ", "ينجم", "يرجع إلى",
                "حركة الصفائح", "انزلاق", "البراكين", "إجهادات"
            ],
        }]
    elif intent == "function":
        stages = [{
            "name": "الوظيفة",
            "query": question + " الوظيفة الأساسية والدور والعمل الذي يؤديه",
            "required": [
                "يضخ", "ضخ", "ينقل", "يوزع", "يساعد", "ينظم",
                "مسؤول عن", "الدورة الدموية", "الدم", "يحمي"
            ],
        }]
    else:
        stages = [{
            "name": "معلومات أساسية",
            "query": question,
            "required": [],
        }]

    subqueries = [x["query"] for x in stages]
    query_vectors = embedding_model.encode(
        subqueries,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    candidate_ids = set()
    for qv in query_vectors:
        scores = embeddings_v2 @ qv
        k = min(retrieval_k, len(scores))
        candidate_ids.update(np.argpartition(scores, -k)[-k:].tolist())

    candidates = []
    seen = set()
    for chunk_id in sorted(candidate_ids):
        chunk = chunks_v2[chunk_id]
        sentences = re.split(r"(?<=[.!؟؛])\s+", chunk.get("text", ""))

        for sentence in sentences:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if len(sentence) < 45:
                continue
            if len(re.findall(r"[\u0600-\u06FF]+", sentence)) < 7:
                continue
            if any(marker in sentence for marker in [
                "انظر أيضًا", "وصلات خارجية", "قائمة المراجع",
                "بوابة معرفة تخصصية"
            ]):
                continue

            key = sentence.casefold()
            if key in seen:
                continue
            seen.add(key)
            candidates.append({
                "title": chunk.get("title", ""),
                "text": sentence
            })

    if not candidates:
        return []

    sentence_vectors = embedding_model.encode(
        [x["title"] + ". " + x["text"] for x in candidates],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )
    similarities = sentence_vectors @ query_vectors.T

    selected = []
    selected_vectors = []

    for stage_index, stage in enumerate(stages):
        ranked = []
        required = stage["required"]

        for idx, candidate in enumerate(candidates):
            text = candidate["text"]
            if required and not any(word in text for word in required):
                continue

            sim = float(similarities[idx, stage_index])
            if sim < min_similarity:
                continue

            # Small evidence bonus only; semantic similarity remains dominant.
            hits = sum(1 for word in required if word in text)
            score = sim + min(hits, 3) * 0.015
            ranked.append((score, idx, sim))

        ranked.sort(reverse=True)

        for score, idx, sim in ranked:
            vector = sentence_vectors[idx]
            if any(float(vector @ old) >= duplicate_threshold for old in selected_vectors):
                continue

            selected.append({
                "title": candidates[idx]["title"],
                "text": candidates[idx]["text"],
                "score": round(sim, 4),
                "stage": stage["name"]
            })
            selected_vectors.append(vector)
            break

    # General questions may return more than one relevant sentence.
    # Specific questions do not get unrelated filler for missing stages.
    if intent == "general" and len(selected) < top_k:
        global_scores = np.max(similarities, axis=1)
        for idx in np.argsort(global_scores)[::-1]:
            if len(selected) >= top_k:
                break
            sim = float(global_scores[idx])
            if sim < min_similarity:
                break
            vector = sentence_vectors[idx]
            if any(float(vector @ old) >= duplicate_threshold for old in selected_vectors):
                continue
            selected.append({
                "title": candidates[idx]["title"],
                "text": candidates[idx]["text"],
                "score": round(sim, 4),
                "stage": "معلومة إضافية"
            })
            selected_vectors.append(vector)

    return selected


def ploto_print_answer_v13(question, embedding_model, embeddings_v2, chunks_v2, **kwargs):
    results = ploto_build_answer_v13(
        question, embedding_model, embeddings_v2, chunks_v2, **kwargs
    )
    print("PLOTO V7 — ANSWER BUILDER V13")
    print("=" * 55)
    print("QUESTION:", question)
    print("SELECTED INFORMATION:")
    if not results:
        print("لم أعثر على معلومات كافية للإجابة بثقة.")
    for item in results:
        print(
            f"\nSTAGE: {item['stage']} | SCORE: {item['score']}\n"
            f"[{item['title']}] {item['text']}"
        )
    print("\nTOTAL:", len(results))
    return results
