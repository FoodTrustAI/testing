"""Deterministic, no-LLM knowledge retrieval for food/adulteration questions.

This is deliberately lexical retrieval over a small curated JSON knowledge file plus the
existing human-review patterns. It does not use embeddings, vector databases, FAISS, or an LLM.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from .errors import ValidationError

LOGGER = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "please", "should", "so", "that", "the", "their", "them",
    "there", "these", "this", "to", "was", "we", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
}


def tokenize(text: Any) -> list[str]:
    raw = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())
    return [token for token in raw.split() if len(token) >= 2 and token not in _STOPWORDS]


class KnowledgeRetriever:
    """Lexical topic retrieval with explicit ambiguity and no-match outcomes."""

    def __init__(
        self,
        knowledge_path: str,
        learned_knowledge_path: str | None = None,
        *,
        min_score: float = 2.5,
        top_k: int = 3,
    ) -> None:
        self.knowledge_path = os.fspath(knowledge_path)
        self.learned_knowledge_path = os.fspath(learned_knowledge_path) if learned_knowledge_path else None
        self.min_score = float(min_score)
        self.top_k = int(top_k)
        self.load_error: str | None = None
        self.entries = self._load_entries()

    # ------------------------------------------------------------------ loading
    def _load_entries(self) -> list[dict]:
        if not os.path.isfile(self.knowledge_path):
            self.load_error = "knowledge_file_missing"
            LOGGER.warning("Knowledge file is missing: %s", self.knowledge_path)
            return []
        try:
            with open(self.knowledge_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            self.load_error = "knowledge_file_invalid"
            LOGGER.warning("Knowledge file could not be read: %s", exc)
            return []

        if not isinstance(payload, list):
            self.load_error = "knowledge_file_invalid"
            LOGGER.warning("Knowledge file must contain a JSON list.")
            return []

        entries: list[dict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            entry_id = str(item.get("id") or "").strip()
            title = str(item.get("title") or "").strip()
            answer = str(item.get("answer") or "").strip()
            if not entry_id or not title or not answer:
                continue
            entries.append(
                {
                    "id": entry_id,
                    "title": title,
                    "questions": [str(value) for value in item.get("questions", []) if str(value).strip()],
                    "keywords": [str(value).lower() for value in item.get("keywords", []) if str(value).strip()],
                    "answer": answer,
                    "limitations": [str(value) for value in item.get("limitations", []) if str(value).strip()],
                    "sources": [str(value) for value in item.get("sources", []) if str(value).strip()],
                    "type": "curated",
                }
            )
        return entries

    def _load_learned_entries(self) -> list[dict]:
        if not self.learned_knowledge_path or not os.path.isfile(self.learned_knowledge_path):
            return []
        try:
            with open(self.learned_knowledge_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(payload, dict):
            return []

        entries: list[dict] = []
        for index, pattern in enumerate(payload.get("learned_patterns", []) or []):
            if not isinstance(pattern, dict):
                continue
            pattern_id = str(pattern.get("pattern_id") or f"pattern-{index + 1}")
            note = str(pattern.get("human_note") or "").strip()
            trigger = str(pattern.get("trigger_condition") or "").strip()
            if not note and not trigger:
                continue
            title = f"Learned human-review pattern {pattern_id}"
            answer = (
                f"Human-reviewed pattern: {note or trigger}. "
                f"Trigger condition: {trigger or 'not recorded'}. "
                "This reflects a specific reviewed case and is not a general food-safety fact."
            )
            entries.append(
                {
                    "id": f"learned-{pattern_id}",
                    "title": title,
                    "questions": [],
                    "keywords": tokenize(f"{note} {trigger} {title}"),
                    "answer": answer,
                    "limitations": [
                        "Learned patterns reflect specific human-reviewed cases and may not generalize."
                    ],
                    "sources": ["agent_memory/learned_knowledge.json"],
                    "type": "learned_pattern",
                }
            )
        return entries

    # ------------------------------------------------------------------ scoring
    @staticmethod
    def _score_entry(normalized_query: str, query_tokens: set[str], entry: dict) -> float:
        score = 0.0
        keyword_tokens: set[str] = set()

        for keyword in entry["keywords"]:
            keyword = keyword.lower().strip()
            if not keyword:
                continue
            keyword_tokens.update(tokenize(keyword))
            if len(keyword) >= 3 and keyword in normalized_query:
                score += 4.0 + min(2.0, 1.0 * len(keyword.split()))
            elif keyword in query_tokens:
                score += 2.0

        title_tokens = set(tokenize(entry["title"]))
        question_tokens: set[str] = set()
        for question in entry["questions"]:
            question_tokens.update(tokenize(question))

        score += 1.5 * len(query_tokens & keyword_tokens)
        score += 1.0 * len(query_tokens & title_tokens)
        score += 0.5 * len(query_tokens & question_tokens)
        return round(score, 3)

    @staticmethod
    def _confidence(score: float) -> float:
        return round(min(0.99, score / (score + 4.0)), 3)

    def query(self, text: str) -> dict:
        query = str(text or "").strip()
        if not query:
            raise ValidationError(
                "Knowledge query is empty.",
                public_message="Provide a food or adulteration question.",
            )
        if not self.entries:
            return {
                "query": query,
                "status": "no_match",
                "answer": "The local knowledge base is unavailable.",
                "matches": [],
                "suggestions": [],
                "load_error": self.load_error,
            }

        normalized_query = " ".join(tokenize(query))
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return {
                "query": query,
                "status": "no_match",
                "answer": "Please ask a more specific food or adulteration question.",
                "matches": [],
                "suggestions": [entry["title"] for entry in self.entries[:5]],
            }

        scored: list[tuple[float, dict]] = []
        for entry in self.entries + self._load_learned_entries():
            score = self._score_entry(normalized_query, query_tokens, entry)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda item: item[0], reverse=True)

        if not scored or scored[0][0] < self.min_score:
            return {
                "query": query,
                "status": "no_match",
                "answer": (
                    "I could not match that question to the local food/adulteration knowledge base. "
                    "Try asking about the image model, the sensor model, sensor units, dataset "
                    "limits, model classes, combined analysis, or how routing works."
                ),
                "matches": [],
                "suggestions": [entry["title"] for entry in self.entries[:6]],
            }

        top = scored[: self.top_k]
        ambiguous = (
            len(top) > 1
            and top[0][0] < 8.0
            and (top[0][0] - top[1][0]) < 1.0
        )

        matches = [
            {
                "id": entry["id"],
                "title": entry["title"],
                "type": entry["type"],
                "score": score,
                "confidence": self._confidence(score),
                "answer": entry["answer"],
                "limitations": entry["limitations"],
                "sources": entry["sources"],
            }
            for score, entry in top
        ]

        if ambiguous:
            answer = (
                "That question matches more than one local topic. Please clarify whether you are "
                "asking about the image model, the sensor model, sensor units, dataset limits, "
                "combined analysis, or routing."
            )
            status = "ambiguous"
        else:
            answer = top[0][1]["answer"]
            status = "matched"

        return {
            "query": query,
            "status": status,
            "answer": answer,
            "matches": matches,
            "suggestions": [entry["title"] for _, entry in top[1:]] if ambiguous else [],
        }

    def status(self) -> dict:
        return {
            "service": "knowledge",
            "available": bool(self.entries),
            "entries": len(self.entries),
            "learned_patterns_available": bool(
                self.learned_knowledge_path and os.path.isfile(self.learned_knowledge_path)
            ),
            "load_error": self.load_error,
            "retrieval": "deterministic_lexical_no_llm",
        }
