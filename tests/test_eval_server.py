"""serve_evals: runs the console asks for, written cases, the judge, and the answers sent back."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import pytest

import costkey
import costkey.client as client_module
import costkey.eval_server as eval_server
from costkey.evals import EvalItem, _input_text, default_eval_score, judge_prompt
from conftest import capturing

ROWS = [
    {"id": "a", "label": "Golden", "input": "Can I get a refund?", "expected": "30 days"},
    {"id": "b", "label": "Golden", "input": "Where is my order?", "expected": "It shipped"},
    {"id": "c", "label": "Golden", "input": {"orderId": 7}, "expected": {"status": "lost"}},
]


class Console:
    """The CostKey API a process serving evals talks to."""

    def __init__(self) -> None:
        self.posts: List[Dict[str, Any]] = []
        self.jobs: List[Dict[str, Any]] = []
        self.poll_status = 200
        self.results_status = 200
        self.job_state = "running"
        console = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, body: Any, status: int = 200) -> None:
                data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/datasets"):
                    self._send({"datasets": [{"id": "ds_1", "name": "support", "revision": 2}]})
                elif self.path.endswith("/export"):
                    self._send("\n".join(json.dumps(row) for row in ROWS))
                else:
                    self._send({}, 404)

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                path = self.path.split("/projects/project-test")[1]
                console.posts.append({"path": path, "body": body, "auth": self.headers.get("Authorization")})
                if path == "/eval-runner/poll":
                    if console.poll_status != 200:
                        self._send({"error": "This token can't run evals."}, console.poll_status)
                    else:
                        self._send({"job": console.jobs.pop(0) if console.jobs and not body.get("stopping") else None})
                elif path.endswith("/update"):
                    self._send({"state": console.job_state})
                else:
                    self._send({"saved": 1}, console.results_status)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/api/v1"

    def answers(self) -> Dict[str, Dict[str, Any]]:
        return {answer["itemId"]: answer for post in self.posts if post["path"].endswith("/results") for answer in post["body"]["results"]}

    def updates(self) -> List[Dict[str, Any]]:
        return [post["body"] for post in self.posts if post["path"].endswith("/update")]


@pytest.fixture
def console(monkeypatch):
    server = Console()
    monkeypatch.setattr(client_module, "_initialized", True)
    monkeypatch.setattr(client_module, "_api_base", server.base)
    monkeypatch.setattr(eval_server, "_POLL_SECONDS", 0.02)
    monkeypatch.setenv("COSTKEY_API_TOKEN", "ck_pat_test")
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()


async def serve_until(done: Any, targets: Any, **options: Any) -> None:
    """Serve evals like an app would: as a task, cancelled at shutdown."""
    task = asyncio.create_task(costkey.serve_evals_async(targets, **options))
    deadline = time.monotonic() + 10
    while not done() and not task.done() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    if task.done():
        await task
    assert done(), "timed out"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def written(expected: Any) -> EvalItem:
    return EvalItem(id="x", label="Golden", note=None, expected=expected, input="Can I get a refund?", output=None, model=None, provider=None, trace_id=None, source_event_id="", text="Can I get a refund?")


def test_runs_a_job_on_async_and_plain_agents_and_sends_the_answers(console):
    phases: List[str] = []
    threads: List[bool] = []

    async def ask(text: str) -> str:
        await asyncio.sleep(0)
        phases.append(f"task:{costkey.get_current_context().get('phase')}")
        return "You have a month." if "refund" in text else "No idea"

    def judge(prompt: str) -> str:
        phases.append(f"judge:{costkey.get_current_context().get('phase')}")
        return 'Sure:\n{"pass": %s, "reason": "Compared"}' % ("true" if "a month" in prompt else "false")

    def workflow(item: EvalItem) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return {"status": "lost", "eta": None}

    console.jobs = [
        {"id": "evj_1", "datasetId": "ds_1", "target": "agent", "name": "New prompt"},
        {"id": "evj_2", "datasetId": "ds_1", "target": "workflow", "name": None},
    ]
    with capturing() as sink:
        asyncio.run(serve_until(
            lambda: sum(update["state"] == "completed" for update in console.updates()) == 2,
            # A lambda that returns a coroutine, and a plain function.
            {"agent": costkey.EvalTarget(lambda item: ask(item.text), description="Answers customers", configuration={"model": "m1"}), "workflow": workflow},
            judge=judge,
        ))

    assert console.posts[0]["auth"] == "Bearer ck_pat_test"
    assert console.posts[0]["body"]["targets"] == [{"name": "agent", "description": "Answers customers"}, {"name": "workflow"}]
    assert console.posts[-1]["body"]["stopping"] is True
    first, second = [post for post in console.posts if post["path"].endswith("/results")][0], console.answers()
    by_item = {answer["itemId"]: answer for answer in first["body"]["results"]}
    assert (by_item["a"]["output"], by_item["a"]["pass"], by_item["a"]["reason"]) == ("You have a month.", True, "Compared")
    assert (by_item["b"]["output"], by_item["b"]["pass"]) == ("No idea", False)
    # Fields are compared exactly; the judge is only for text.
    assert (second["c"]["output"], second["c"]["pass"]) == ({"status": "lost", "eta": None}, True)
    assert threads == [False] * 3, "plain functions must not block the event loop"
    assert phases.count("task:candidate") == 3 and "judge:judge" in phases and "judge:candidate" not in phases
    done = [update for update in console.updates() if update["state"] == "completed"][0]
    assert done["total"] == 3 and first["path"] == f"/datasets/ds_1/evals/{done['executionId']}/results"
    executions = [event for event in sink.events if event.event_type == "lifecycle" and event.entity_type == "execution" and event.lifecycle == "started"]
    assert [event.group_name for event in executions] == ["New prompt", "workflow"]


def test_stops_when_cancelled_in_the_console(console):
    console.jobs = [{"id": "evj_1", "datasetId": "ds_1", "target": "t", "name": None}]
    console.job_state = "cancelled"
    ran: List[str] = []

    async def slow(item: EvalItem) -> str:
        ran.append(item.id)
        await asyncio.sleep(0.3)
        return "x"

    with capturing():
        asyncio.run(serve_until(lambda: len([post for post in console.posts if post["path"] == "/eval-runner/poll"]) > 1, {"t": costkey.EvalTarget(slow, concurrency=1)}))
    assert ran == ["a"]
    assert {update["state"] for update in console.updates()} == {"running"}


def test_stopping_the_process_mid_run_says_so(console):
    console.jobs = [{"id": "evj_1", "datasetId": "ds_1", "target": "t", "name": None}]

    async def forever(item: EvalItem) -> None:
        await asyncio.sleep(60)

    with capturing():
        asyncio.run(serve_until(lambda: any("executionId" in update for update in console.updates()), {"t": forever}))
    assert console.updates()[-1]["error"] == "The process running this eval was stopped"


def test_refuses_clearly(console, monkeypatch):
    console.poll_status = 403
    with capturing(), pytest.raises(RuntimeError, match=r"refused \(403\): This token can't run evals"):
        costkey.serve_evals({"t": lambda item: None})
    with pytest.raises(TypeError, match="needs targets"):
        costkey.serve_evals({})
    monkeypatch.delenv("COSTKEY_API_TOKEN")
    with pytest.raises(RuntimeError, match="token that can run evals"):
        costkey.serve_evals({"t": lambda item: None})


def test_run_eval_with_a_read_only_token_and_a_broken_judge(console):
    console.results_status = 403

    def task(item: EvalItem) -> str:
        if item.id == "b":
            raise ValueError("boom")
        return "It is 30 days"

    with capturing():
        summary = costkey.run_eval("support", task, judge=lambda prompt: "I can't say")
    assert (summary.total, summary.scored, summary.passed, summary.failed, summary.errors) == (3, 2, 0, 2, 2)
    unscored = next(result for result in summary.results if result.item_id == "a")
    assert (unscored.passed, unscored.reason) == (None, "The answer couldn't be scored")


def test_default_score_for_written_cases():
    assert default_eval_score(written("30 days"), "You have  30\nDays to return it.").passed is True
    assert default_eval_score(written("30 days"), {"answer": "Within 30 days"}).passed is True
    assert default_eval_score(written("30 days"), "No refunds").passed is False
    assert default_eval_score(written(42), {"total": 42}).passed is True
    assert default_eval_score(written(None), "anything").passed is None
    expected = {"type": "refund", "order": {"id": 7}, "vip": True}
    assert default_eval_score(written(expected), {"type": "refund", "order": {"id": 7, "total": 12}, "vip": True}).passed is True
    assert default_eval_score(written(expected), json.dumps(expected)).passed is True
    assert default_eval_score(written(expected), {"type": "refund", "order": {"id": 8}, "vip": True}).reason == "order.id: expected 7, got 8"
    assert default_eval_score(written(expected), {"type": "refund", "order": {"id": 7}, "vip": 1}).passed is False
    assert default_eval_score(written(expected), "sorry").passed is False


def test_question_text_and_judge_prompt():
    assert _input_text({"messages": [{"role": "user", "content": "First"}, {"role": "user", "content": [{"type": "text", "text": "Last"}]}, {"role": "assistant", "content": "ok"}]}) == "Last"
    assert _input_text({"contents": [{"role": "user", "parts": [{"text": "Gemini"}]}]}) == "Gemini"
    assert _input_text({"question": "Named"}) == "Named" and _input_text({"orderId": 4}) == "" and _input_text(None) == ""
    prompt = judge_prompt(written("30 days"), {"content": [{"type": "text", "text": "A month"}]})
    assert all(part in prompt for part in ("Can I get a refund?", "30 days", "A month"))
