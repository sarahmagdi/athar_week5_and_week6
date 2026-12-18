"""Offline tests: the tools, and the agent loop with a fake model client.

Run with:  python -m unittest discover tests
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import run_agent  # noqa: E402
from tools import calculator, get_current_datetime, lookup_order, run_tool  # noqa: E402


class ToolTests(unittest.TestCase):
    def test_calculator_math(self):
        self.assertEqual(calculator("2 + 3 * 4")["result"], 14)
        self.assertEqual(calculator("sqrt(16) + 2^3")["result"], 12)
        self.assertAlmostEqual(calculator("pi * 2")["result"], 6.283185307, places=6)

    def test_calculator_blocks_code(self):
        self.assertIn("error", calculator("__import__('os').system('ls')"))
        self.assertIn("error", calculator("open('x')"))
        self.assertIn("error", calculator("1/0"))
        self.assertIn("error", calculator("9**9**9"))

    def test_lookup(self):
        self.assertEqual(lookup_order("a1002")["customer"], "Omar Hassan")
        self.assertIn("error", lookup_order("Z999"))

    def test_datetime(self):
        self.assertIn("date", get_current_datetime("Africa/Cairo"))
        self.assertIn("error", get_current_datetime("Not/AZone"))

    def test_run_tool_bad_input(self):
        self.assertIn("error", json.loads(run_tool("nope", "{}")))
        self.assertIn("error", json.loads(run_tool("calculator", "not json")))


class FakeClient:
    """Pretends to be the OpenAI client: first asks for a tool, then answers."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs["messages"])))
        if len(self.calls) == 1:
            call = NS(id="call_1", function=NS(name="calculator",
                                               arguments='{"expression": "6*7"}'))
            msg = NS(content=None, tool_calls=[call])
        else:
            msg = NS(content="The answer is 42.", tool_calls=None)
        return NS(choices=[NS(message=msg)])


class AgentLoopTests(unittest.TestCase):
    def test_tool_loop_and_full_history(self):
        messages = [{"role": "system", "content": "sys"},
                    {"role": "user", "content": "What is 6*7?"}]
        client = FakeClient()
        answer = run_agent(client, "fake", messages, 0.0, 100)

        self.assertEqual(answer, "The answer is 42.")
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(json.loads(messages[3]["content"])["result"], 42)
        # The second request contained the whole history, including the tool result.
        self.assertEqual(len(client.calls[1]), 4)


if __name__ == "__main__":
    unittest.main()
