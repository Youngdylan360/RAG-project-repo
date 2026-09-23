from unittest import TestCase

from django.test import TestCase as DjangoTestCase
from langchain_core.messages import HumanMessage, AIMessage

from .agent import ProductionAgent
from .models import user_profile


class FallbackRoutingTests(TestCase):
    def test_primary_failure_routes_to_fallback(self):
        agent = ProductionAgent()

        class BrokenPrimaryLLM:
            def invoke(self, message):
                raise ValueError("model is required.")

        class FakeFallbackLLM:
            def invoke(self, message):
                return AIMessage(content="fallback response")

        agent.primary_llm = BrokenPrimaryLLM()
        agent.fallback_enabled = True
        agent.fallback_llm = FakeFallbackLLM()

        result = agent.graph.invoke({
            "message": [HumanMessage(content="hello")],
            "error": None,
            "retry_count": 0,
            "model_used": ""
        })

        self.assertEqual(result["model_used"], "fallback")
        self.assertEqual(result["message"][-1].content, "fallback response")


class TrackingBudgetTests(DjangoTestCase):
    def test_budgeted_llm_handles_missing_token_abuse_record(self):
        from .tracking import BudgetedLLM

        user = user_profile.objects.create(browser_used="Chrome")

        result = BudgetedLLM(max_token=10).invoke("x " * 25, str(user.user_id))

        self.assertIsNone(result)
