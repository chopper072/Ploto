"""PLOTO three-brain runtime: language, conversation, and grounded knowledge.

The language brain is model-agnostic: a small adapter supplies next-token inference.
The knowledge brain only returns evidence-backed material from the V14 retriever.
"""
from collections import deque
import re
from typing import Callable, Optional


class LinguisticBrain:
    def __init__(self, tokenizer, next_token: Callable, max_context_tokens: int = 512,
                 stop_token_ids=()):
        if tokenizer is None or not callable(next_token):
            raise ValueError("tokenizer and next_token callback are required")
        self.tokenizer = tokenizer
        self.next_token = next_token
        self.max_context_tokens = max(1, int(max_context_tokens))
        token_to_id = getattr(tokenizer, "token_to_id", None)
        self.bos_token_id = token_to_id("[BOS]") if callable(token_to_id) else None
        eos_token_id = token_to_id("[EOS]") if callable(token_to_id) else None
        self.stop_token_ids = set(int(token_id) for token_id in stop_token_ids)
        if eos_token_id is not None:
            self.stop_token_ids.add(int(eos_token_id))

    def generate(self, prompt: str, max_new_tokens: int = 96, stop_ids=()):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        ids = list(self.tokenizer.encode(prompt).ids)
        if not ids:
            return ""
        if self.bos_token_id is not None:
            ids.insert(0, int(self.bos_token_id))
        generated = list(ids)
        stop_ids = self.stop_token_ids | {int(token_id) for token_id in stop_ids}
        for _ in range(max(0, int(max_new_tokens))):
            context = generated[-self.max_context_tokens:]
            # Repetition penalties must apply to generated output, not the user's prompt.
            new_tokens = generated[len(ids):]
            token_id = int(self.next_token(context, new_tokens[-64:]))
            if token_id in stop_ids:
                break
            generated.append(token_id)
        # Decode only newly generated tokens; never echo the full conversation prompt.
        return self.tokenizer.decode(generated[len(ids):], skip_special_tokens=True).strip()


class ConversationBrain:
    def __init__(self, max_turns: int = 12):
        self.history = deque(maxlen=max(1, int(max_turns)))

    def add_user(self, text: str):
        if text and text.strip():
            self.history.append({"role": "user", "text": text.strip()})

    def add_assistant(self, text: str):
        if text and text.strip():
            self.history.append({"role": "assistant", "text": text.strip()})

    def build_prompt(self, current_message: str, system_instruction: Optional[str] = None):
        if not isinstance(current_message, str) or not current_message.strip():
            raise ValueError("message must be non-empty")
        lines = []
        if system_instruction:
            lines.append("تعليمات: " + system_instruction.strip())
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "PLOTO"
            lines.append(role + ": " + turn["text"])
        lines.append("User: " + current_message.strip())
        lines.append("PLOTO:")
        return "\n".join(lines)

    def reset(self):
        self.history.clear()


class KnowledgeBrain:
    def __init__(self, answer_function: Callable):
        if not callable(answer_function):
            raise ValueError("answer_function must be callable")
        self.answer_function = answer_function

    def answer(self, question: str):
        result = self.answer_function(question)
        if not isinstance(result, dict) or "answer" not in result:
            raise ValueError("knowledge engine returned an invalid result")
        return result


class PLOTOBrain:
    """Coordinates the three brains without presenting unsupported knowledge as fact."""
    KNOWLEDGE_CUES = (
        "ما هو", "ما هي", "من هو", "من هي", "لماذا", "كيف", "متى",
        "أين", "اشرح", "عرّف", "ما سبب", "ما وظيفة", "كم", "هل",
        "ماذا", "واش", "شنو", "شو", "ايش", "إيش", "وش", "ازاي", "إزاي",
        "ليه", "شلون", "اشلون", "what is", "who is", "why", "how", "when",
        "where", "explain", "define", "how many", "what causes"
    )
    SOCIAL_PREFIXES = (
        "مرحبا", "مرحباً", "السلام عليكم", "صباح الخير", "مساء الخير",
        "كيف حالك", "كيفك", "أهلا", "اهلا", "شكرا", "شكرًا",
        "hello", "hi ", "hey", "how are you", "thank you"
    )

    @staticmethod
    def _clean_message(message: str) -> str:
        return " ".join(
            message.casefold().strip().replace("؟", "").replace("?", "")
            .replace("!", "").replace(".", "").replace("،", "").split()
        )

    @classmethod
    def _quick_reply(cls, message: str):
        """Reliable small-talk replies for common greetings; keep them out of the LM."""
        clean = cls._clean_message(message)
        if clean in {"السلام عليكم", "سلام عليكم", "السلام", "assalamu alaikum"}:
            return "وعليكم السلام ورحمة الله وبركاته! كيف أستطيع مساعدتك؟"
        if clean in {"مرحبا", "مرحباً", "اهلا", "أهلا", "أهلاً", "هلا", "hello", "hi", "hey"}:
            return "مرحبًا! سعيد بوجودك. كيف أستطيع مساعدتك؟"
        if clean in {"كيف حالك", "كيفك", "واش راك", "واش راكي", "لاباس", "شلونك", "كيف الحال", "how are you"}:
            return "أنا بخير، شكرًا لسؤالك! كيف يمكنني مساعدتك؟"
        if clean in {"شكرا", "شكرًا", "مشكور", "يعطيك الصحة", "thanks", "thank you"}:
            return "العفو! أنا هنا إذا احتجت إلى أي مساعدة."
        return None

    @classmethod
    def _is_knowledge_question(cls, message: str) -> bool:
        normalized = cls._clean_message(message)
        if any(normalized.startswith(prefix) for prefix in cls.SOCIAL_PREFIXES):
            return False
        return any(cue in normalized for cue in cls.KNOWLEDGE_CUES)

    FOLLOW_UP_CUES = (
        "ماذا عنه", "ماذا عنها", "وماذا عنه", "وماذا عنها",
        "ما هي فوائده", "ما هي اضراره", "ما فوائده", "ما اضراره",
        "هل هو", "هل يمكن ذلك", "هل هذا", "ومتى حدث ذلك",
        "اشرح اكثر", "وضح اكثر", "لم افهم", "لم أفهم", "اكمل الشرح", "تابع الشرح",
        "and what about it", "what about it", "how about that", "tell me more",
        "continue", "explain more", "why is that", "and then",
        "what are its benefits", "what are its risks", "can it", "does it", "is it"
    )

    def _contextualize_follow_up(self, message: str) -> str:
        """Resolve pronoun-only follow-ups without mixing in a new named topic."""
        normalized = self._clean_message(message)
        is_elliptical = any(cue in normalized for cue in self.FOLLOW_UP_CUES)
        if not is_elliptical:
            return message
        previous_user = next(
            (turn["text"] for turn in reversed(self.conversation.history)
             if turn["role"] == "user"),
            ""
        )
        if not previous_user:
            return message
        return previous_user + " " + message

    def __init__(self, language: LinguisticBrain, conversation: ConversationBrain,
                 knowledge: KnowledgeBrain, system_instruction: str = ""):
        self.language = language
        self.conversation = conversation
        self.knowledge = knowledge
        self.system_instruction = system_instruction

    @staticmethod
    def _knowledge_abstention(message: str) -> str:
        """Abstain clearly in the user's likely language when retrieval has no evidence."""
        if re.search(r"[\u0600-\u06FF]", message):
            return (
                "لا أملك في قاعدة معرفتي الحالية معلومات موثوقة تكفي للإجابة عن هذا السؤال. "
                "إذا حدّدت الموضوع أكثر، سأحاول مساعدتك."
            )
        normalized = message.casefold()
        if any(word in normalized for word in ("bonjour", "explique", "pourquoi", "comment", "est-ce")):
            return (
                "Je n’ai pas suffisamment d’informations fiables dans ma base de connaissances "
                "actuelle pour répondre. Vous pouvez préciser le sujet."
            )
        if any(word in normalized for word in ("hola", "explica", "por qué", "como", "qué es")):
            return (
                "No tengo información fiable suficiente en mi base de conocimientos actual "
                "para responder. Puedes precisar el tema."
            )
        return (
            "I don't have enough reliable information in my current knowledge base to answer "
            "that confidently. Please clarify the topic and I'll try to help."
        )

    def respond(self, message: str, max_new_tokens: int = 96):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be non-empty")
        message = message.strip()
        quick_reply = self._quick_reply(message)
        if quick_reply is not None:
            self.conversation.add_user(message)
            self.conversation.add_assistant(quick_reply)
            return {"answer": quick_reply, "route": "conversation", "evidence": []}

        retrieval_question = self._contextualize_follow_up(message)
        is_knowledge_question = (
            self._is_knowledge_question(message)
            or retrieval_question != message
        )
        evidence = []
        if is_knowledge_question:
            result = self.knowledge.answer(retrieval_question)
            if result.get("grounded") and result.get("answer"):
                response = result["answer"]
                evidence = result.get("evidence", [])
                route = "knowledge"
            else:
                # Do not turn a failed retrieval into an unsupported hallucination.
                response = self._knowledge_abstention(message)
                route = "knowledge_abstention"
            self.conversation.add_user(message)
        else:
            prompt = self.conversation.build_prompt(message, self.system_instruction)
            self.conversation.add_user(message)
            response = self.language.generate(prompt, max_new_tokens=max_new_tokens)
            route = "conversation"
        self.conversation.add_assistant(response)
        return {"answer": response, "route": route, "evidence": evidence}
