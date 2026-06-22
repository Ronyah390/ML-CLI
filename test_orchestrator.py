import unittest
import os
import json
from pathlib import Path

from orchestrator import MultiAgentOrchestrator
from agents.api.api_agent import APIAgent

# ── Mocking classes for tool calling tests ──────────────────────────────────────

class MockFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments

class MockToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.function = MockFunction(name, arguments)

class MockMessage:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []
        self.role = "assistant"

class MockChoice:
    def __init__(self, content, tool_calls=None):
        self.message = MockMessage(content, tool_calls)

class MockResponse:
    def __init__(self, content, tool_calls=None):
        self.choices = [MockChoice(content, tool_calls)]

class MockChatCompletions:
    def __init__(self, responses):
        self.responses = responses
        self.calls = 0

    async def create(self, **kwargs):
        res = self.responses[self.calls]
        self.calls += 1
        return res

class MockClient:
    def __init__(self, responses):
        self.chat = type('obj', (object,), {
            'completions': MockChatCompletions(responses)
        })()


# ── Fake agent for flow verification ───────────────────────────────────────────

class FakeAgent:
    """Stand-in for APIAgent: returns canned responses keyed on prompt content."""

    def __init__(self, name, work_output, fail_on=None):
        self.name = name
        self.provider = name
        self.api_key = "test-key"
        self.default_model = "fake/model"
        self.work_output = work_output
        self.fail_on = fail_on or []

    async def call(self, prompt, **kwargs):
        p = prompt.lower()
        for condition in self.fail_on:
            if condition in p:
                return {"agent": self.name, "output": f"Simulated error for {condition}", "cost": 0.0, "success": False}

        if "json array of strings" in p:               # plan phase
            out = '["research the topic", "write the code"]'
        elif "final synthesizer" in p:                  # synthesize phase
            out = "FINAL MERGED ANSWER"
        elif "reply exactly: 'looks good.'" in p:        # review phase
            out = "Looks good."
        elif "senior reviewer fixing" in p:              # repair phase
            out = "REPAIRED OUTPUT"
        else:                                            # sub-task execution
            out = (
                f"{self.work_output}\n\n---TEAM MESSAGE---\n"
                "BUILT: a thing\nDECISION: chose X because Y\nCONCERN: none\n---END---"
            )
        return {"agent": self.name, "output": out, "cost": 0.0, "success": True}


class TestMultiAgentFlow(unittest.IsolatedAsyncioTestCase):

    def _orchestrator(self, agents):
        orch = MultiAgentOrchestrator()
        orch.api_agents = {a.name: a for a in agents}
        orch.active_agents = [a.name for a in agents]
        orch.main_agent = agents[0].name
        return orch

    async def test_multi_agent_run_plans_dispatches_and_synthesizes(self):
        orch = self._orchestrator([
            FakeAgent("openrouter", "openrouter work"),
            FakeAgent("tokenrouter", "tokenrouter work"),
        ])

        events = []
        result = await orch.run(
            "Build a CLI tool", status_callback=lambda e, d=None: events.append(e)
        )

        self.assertEqual(result["output"], "FINAL MERGED ANSWER")
        self.assertEqual(result["api_cost"], 0.0)
        self.assertEqual(len(result["subtasks"]), 2)            # plan produced 2 tasks
        self.assertTrue(set(result["agents_used"]) <= {"openrouter", "tokenrouter"})
        for ev in ("plan_start", "plan_done", "dispatch_start",
                   "review_start", "synth_start", "synth_done"):
            self.assertIn(ev, events)

    async def test_single_agent_is_direct(self):
        orch = self._orchestrator([FakeAgent("openrouter", "solo answer")])
        result = await orch.run("Quick question")
        self.assertIn("solo answer", result["output"])
        self.assertEqual(result["subtasks"][0]["agent"], "openrouter")

    async def test_planner_failover(self):
        # First agent fails to plan; second agent succeeds.
        orch = self._orchestrator([
            FakeAgent("agent1", "work1", fail_on=["json array of strings"]),
            FakeAgent("agent2", "work2"),
        ])
        result = await orch.run("Test plan failover")
        # Planner failover updates lead to agent2, which synthesizes.
        self.assertEqual(result["output"], "FINAL MERGED ANSWER")
        self.assertIn("agent2", result["agents_used"])

    async def test_subtask_retry_and_reassignment(self):
        # agent1 fails on sub-task execution.
        orch = self._orchestrator([
            FakeAgent("agent1", "work1", fail_on=["your sub-task"]),
            FakeAgent("agent2", "work2"),
        ])
        result = await orch.run("Test retry")
        # The failed subtask should be retried and run on agent2 successfully.
        self.assertEqual(result["output"], "FINAL MERGED ANSWER")
        self.assertIn("agent2", result["agents_used"])

    async def test_synthesizer_failover(self):
        # lead agent fails to synthesize; fallback to agent2.
        orch = self._orchestrator([
            FakeAgent("agent1", "work1", fail_on=["final synthesizer"]),
            FakeAgent("agent2", "work2"),
        ])
        result = await orch.run("Test synth failover")
        # Fallback synthesizer should succeed with agent2
        self.assertEqual(result["output"], "FINAL MERGED ANSWER")


class TestAPIAgentToolCalling(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # Set up a test API agent
        os.environ["OPENROUTER_API_KEY"] = "fake-key-for-test"
        self.agent = APIAgent("openrouter", "openrouter")
        self.temp_file = Path("temp_test.txt")

    def tearDown(self):
        if self.temp_file.exists():
            try:
                self.temp_file.unlink()
            except Exception:
                pass
        os.environ.pop("OPENROUTER_API_KEY", None)

    async def test_api_agent_tool_calling_loop(self):
        # Prepare mock responses: first returns a tool call, second returns final answer text.
        responses = [
            MockResponse(None, tool_calls=[MockToolCall("call_1", "write_file", '{"path": "temp_test.txt", "content": "hello tool execution"}')]),
            MockResponse("File has been successfully created.")
        ]
        self.agent.client = MockClient(responses)

        result = await self.agent.call("write hello to temp_test.txt", enable_tools=True)
        self.assertTrue(result["success"])
        self.assertEqual(result["output"], "File has been successfully created.")

        # Verify that the tool was actually executed and wrote the file
        self.assertTrue(self.temp_file.exists())
        self.assertEqual(self.temp_file.read_text(encoding='utf-8'), "hello tool execution")

    async def test_api_agent_tool_calling_fallback(self):
        # Prepare a mock completions endpoint that raises an error when 'tools' is present
        # but succeeds with a text-only response when retried without 'tools'.
        class MockFailingChatCompletions:
            def __init__(self):
                self.calls = 0

            async def create(self, **kwargs):
                self.calls += 1
                if "tools" in kwargs:
                    raise Exception("Invalid parameter: tools parameter is not supported by this model.")
                return MockResponse("Text-only fallback response")

        class MockFailingClient:
            def __init__(self):
                self.chat = type('obj', (object,), {
                    'completions': MockFailingChatCompletions()
                })()

        self.agent.client = MockFailingClient()

        result = await self.agent.call("do something", enable_tools=True)
        self.assertTrue(result["success"])
        self.assertEqual(result["output"], "Text-only fallback response")

    async def test_search_web_tool(self):
        import httpx
        from agents.api.tools import execute_tool

        mock_html = """
        <html>
        <body>
        <a class="result__a" href="http://example.com">FIFA World Cup 2026</a>
        <a class="result__snippet" href="http://example.com">The official schedule and details for the FIFA World Cup 2026.</a>
        </body>
        </html>
        """

        class MockHTTPXResponse:
            def __init__(self, text, status_code=200):
                self.text = text
                self.status_code = status_code

        original_get = httpx.AsyncClient.get
        async def mock_get(client_self, url, **kwargs):
            return MockHTTPXResponse(mock_html)

        httpx.AsyncClient.get = mock_get

        try:
            result = await execute_tool("search_web", {"query": "fifa 2026"})
            self.assertIn("Title: FIFA World Cup 2026", result)
            self.assertIn("Snippet: The official schedule and details", result)
        finally:
            httpx.AsyncClient.get = original_get

    async def test_actions_logging_in_run(self):
        os.environ["OPENROUTER_API_KEY"] = "fake-key"
        agent = APIAgent("openrouter", "openrouter")

        responses = [
            MockResponse(None, tool_calls=[MockToolCall("call_1", "write_file", '{"path": "temp_action.txt", "content": "action log"}')]),
            MockResponse("Final synthesized answer")
        ]
        agent.client = MockClient(responses)

        orch = MultiAgentOrchestrator()
        orch.api_agents = {"openrouter": agent}
        orch.active_agents = ["openrouter"]
        orch.main_agent = "openrouter"

        result = await orch.run("write something to temp_action.txt")

        self.assertIn("actions", result)
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(result["actions"][0]["tool"], "write_file")
        self.assertEqual(result["actions"][0]["arguments"]["path"], "temp_action.txt")

        temp_file = Path("temp_action.txt")
        if temp_file.exists():
            temp_file.unlink()
        os.environ.pop("OPENROUTER_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
