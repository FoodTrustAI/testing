"""Unit tests for deterministic knowledge retrieval (no LLM, no embeddings)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from foodtrust.errors import ValidationError
from foodtrust.knowledge import KnowledgeRetriever

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KNOWLEDGE_PATH = os.path.join(REPO_ROOT, "knowledge", "food_knowledge.json")
LEARNED_PATH = os.path.join(REPO_ROOT, "agent_memory", "learned_knowledge.json")


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.retriever = KnowledgeRetriever(KNOWLEDGE_PATH, LEARNED_PATH)

    def test_image_model_question_matches(self):
        result = self.retriever.query("What classes can the image model predict?")
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["matches"][0]["id"], "image-model-classes")
        self.assertIn("Red_Chilli_Authentic", result["answer"])
        self.assertIn("Turmeric_Adulterated", result["answer"])

    def test_sensor_unit_question_matches(self):
        result = self.retriever.query("What sensor units are expected?")
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["matches"][0]["id"], "sensor-units")
        self.assertIn("lux", result["answer"])

    def test_dataset_limitation_question_matches(self):
        result = self.retriever.query("Can the sensor model be trusted in the real world?")
        self.assertEqual(result["status"], "matched")
        self.assertIn("synthetic", result["answer"].lower())

    def test_unrelated_question_returns_no_match(self):
        result = self.retriever.query("How do I cook rice?")
        self.assertEqual(result["status"], "no_match")
        self.assertTrue(result["suggestions"])
        self.assertEqual(result["matches"], [])

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValidationError):
            self.retriever.query("   ")

    def test_missing_knowledge_file_degrades_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            retriever = KnowledgeRetriever(os.path.join(directory, "missing.json"))
            result = retriever.query("image model classes")
            self.assertEqual(result["status"], "no_match")
            self.assertEqual(result["load_error"], "knowledge_file_missing")

    def test_learned_pattern_is_searchable_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            learned = os.path.join(directory, "learned_knowledge.json")
            with open(learned, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "learned_patterns": [
                            {
                                "pattern_id": "PAT-0001",
                                "human_note": "Dim kitchen LED lowered the R/G ratio",
                                "trigger_condition": "Low-light shift on authentic chilli",
                            }
                        ]
                    },
                    handle,
                )
            retriever = KnowledgeRetriever(KNOWLEDGE_PATH, learned)
            result = retriever.query("Dim kitchen LED R/G ratio")
            self.assertEqual(result["status"], "matched")
            self.assertEqual(result["matches"][0]["type"], "learned_pattern")
            self.assertIn("PAT-0001", result["matches"][0]["title"])

    def test_retrieval_is_deterministic(self):
        first = self.retriever.query("What features does the sensor model use?")
        second = self.retriever.query("What features does the sensor model use?")
        self.assertEqual(first, second)
        self.assertFalse(first.get("llm_used", False))

    def test_status_reports_no_llm(self):
        status = self.retriever.status()
        self.assertEqual(status["retrieval"], "deterministic_lexical_no_llm")
        self.assertGreater(status["entries"], 0)


if __name__ == "__main__":
    unittest.main()
