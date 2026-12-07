"""Unit tests for the deterministic no-LLM router."""

from __future__ import annotations

import unittest

from foodtrust.router import classify_text_intent, route_request
from tests.helpers import complete_sensor_payload


class RouterTests(unittest.TestCase):
    def test_image_and_complete_sensor_selects_combined(self):
        decision = route_request(has_image=True, sensor_payload=complete_sensor_payload())
        self.assertEqual(decision.service, "combined")
        self.assertFalse(decision.to_dict()["llm_used"])

    def test_image_only_selects_image(self):
        decision = route_request(has_image=True)
        self.assertEqual(decision.service, "image")
        self.assertEqual(decision.sensor_status, "absent")

    def test_image_with_partial_sensor_selects_image_with_warning(self):
        decision = route_request(has_image=True, sensor_payload={"temperature": 28.4})
        self.assertEqual(decision.service, "image")
        self.assertEqual(decision.sensor_status, "partial")
        self.assertTrue(any("incomplete" in warning.lower() for warning in decision.warnings))

    def test_complete_sensor_only_selects_sensor(self):
        decision = route_request(sensor_payload=complete_sensor_payload())
        self.assertEqual(decision.service, "sensor")

    def test_partial_sensor_selects_clarification(self):
        decision = route_request(sensor_payload={"temperature": 28.4, "gas": 400})
        self.assertEqual(decision.service, "clarification")
        self.assertEqual(decision.intent, "sensor_incomplete")
        self.assertIn("humidity", decision.missing_sensor_fields)
        self.assertIn("light", decision.missing_sensor_fields)

    def test_invalid_sensor_selects_clarification(self):
        decision = route_request(
            sensor_payload={"temperature": "hot", "humidity": 50, "gas": 400, "light": 300}
        )
        self.assertEqual(decision.service, "clarification")
        self.assertEqual(decision.sensor_status, "invalid")
        self.assertTrue(decision.sensor_errors)

    def test_general_knowledge_question_selects_knowledge(self):
        decision = route_request(query="What classes can the image model predict?")
        self.assertEqual(decision.service, "knowledge")
        self.assertEqual(decision.intent, "knowledge")

    def test_short_topic_selects_knowledge(self):
        decision = route_request(query="red chilli adulteration")
        self.assertEqual(decision.service, "knowledge")

    def test_ambiguous_text_selects_clarification(self):
        decision = route_request(query="hello there")
        self.assertEqual(decision.service, "clarification")

    def test_action_without_input_selects_clarification(self):
        decision = route_request(query="analyze my sample")
        self.assertEqual(decision.service, "clarification")
        self.assertEqual(decision.intent, "model_action")

    def test_empty_request_selects_clarification(self):
        decision = route_request()
        self.assertEqual(decision.service, "clarification")
        self.assertEqual(decision.intent, "empty")

    def test_aliases_are_recognized_for_sensor_routing(self):
        decision = route_request(
            sensor_payload={
                "temp_avg": 28.4,
                "humidity_avg": 59.2,
                "gas_adc_avg": 412,
                "light_lux_avg": 315,
            }
        )
        self.assertEqual(decision.service, "sensor")
        self.assertEqual(decision.sensor_status, "complete")

    def test_intent_classifier_is_explainable(self):
        self.assertEqual(classify_text_intent("why is validation needed?"), "knowledge")
        self.assertEqual(classify_text_intent("scan this image"), "model_action")
        self.assertEqual(classify_text_intent(""), "empty")


if __name__ == "__main__":
    unittest.main()
