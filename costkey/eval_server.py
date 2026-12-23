"""Evals started from the console.

``serve_evals`` tells CostKey which agents and workflows this process can run,
and asks for work every few seconds. When someone presses Run on a dataset, it
runs the cases through your function here and sends the answers back. All
requests go out from this process, so it works on a laptop or in a private
network, and your model keys stay put. A port of ``CostKey.serveEvals`` in the
TypeScript SDK.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import os
import socket
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Union
from urllib.parse import quote

from costkey.evals import Judge, Scorer, Task, _Api, _Hooks, run_eval_async
from costkey.version import __version__

__all__ = ["EvalTarget", "serve_evals", "serve_evals_async"]

logger = logging.getLogger("costkey")

_POLL_SECONDS = 3.0
_MAX_WAIT_SECONDS = 60.0
#: Also how soon a cancelled run stops.
_HEARTBEAT_SECONDS = 2.0


@dataclass
class EvalTarget:
    """An agent, workflow or model call people can run from the console."""

    #: Runs one case and returns its answer; may be a coroutine function.
    task: Task
    #: Shown under the name in the console.
    description: Optional[str] = None
    #: Your own scorer, instead of the judge or the default one.
    score: Optional[Scorer] = None
    judge: Optional[Judge] = None
    #: What this version is, such as ``{"model": ..., "prompt": "v3"}``; shown on its runs.
    configuration: Optional[Mapping[str, Any]] = None
    #: Cases run at once.
    concurrency: int = 2


Targets = Mapping[str, Union[Task, EvalTarget]]


def serve_evals(targets: Targets, *, judge: Optional[Judge] = None, api_token: Optional[str] = None) -> None:
    """Let people run evals on your agents and workflows from the console.

    Runs until interrupted, so call it from a script of its own::

        costkey.init()
        costkey.serve_evals({"support-agent": lambda item: agent.ask(item.text)})

    ``targets`` maps the name the console shows to a function (or an
    :class:`EvalTarget`) that answers one case; plain and async functions both
    work. ``judge(prompt)`` sends a prompt to a model of yours and returns its
    reply, to compare answers with expected text by meaning. Needs a token that
    can run evals, as ``api_token`` or ``COSTKEY_API_TOKEN``. Inside an async
    app, start :func:`serve_evals_async` as a task instead.
    """
    def say(message: str) -> None:
        print(f"[costkey] {message}", file=sys.stderr, flush=True)

    try:
        asyncio.run(_serve(targets, judge, api_token, say))
    except KeyboardInterrupt:
        pass


async def serve_evals_async(targets: Targets, *, judge: Optional[Judge] = None, api_token: Optional[str] = None) -> None:
    """:func:`serve_evals` on the running event loop, so async agents can share your
    app's clients. Cancel the task to stop. Plain functions run on threads.
    Progress goes to the ``costkey`` logger."""
    await _serve(targets, judge, api_token, lambda message: logger.info("costkey: %s", message))


async def _serve(targets: Targets, judge: Optional[Judge], api_token: Optional[str], say: Callable[[str], None]) -> None:
    from costkey import client
    from costkey.patch import _state

    if not client._initialized or not client._api_base:
        raise RuntimeError("costkey.serve_evals() needs costkey.init() with a DSN first")
    served: Dict[str, EvalTarget] = {
        str(name): target if isinstance(target, EvalTarget) else EvalTarget(task=target) for name, target in dict(targets or {}).items()
    }
    if not served or not all(callable(target.task) for target in served.values()):
        raise TypeError('costkey.serve_evals() needs targets: {"my-agent": lambda item: my_agent(item.text)}')
    token = api_token or os.environ.get("COSTKEY_API_TOKEN")
    if not token:
        raise RuntimeError(
            "costkey.serve_evals() needs a token that can run evals: pass api_token or set COSTKEY_API_TOKEN "
            "(create one from a dataset's Run eval panel in the console)"
        )
    await _Server(_Api(client._api_base, _state.project_id, token), token, served, judge, say).run()


class _Server:
    def __init__(self, api: _Api, token: str, targets: Dict[str, EvalTarget], judge: Optional[Judge], say: Callable[[str], None]) -> None:
        self.say = say
        self.api = api
        self.token = token
        self.targets = targets
        self.judge = judge
        self.runner_id = f"run_{uuid.uuid4().hex}"
        self.names = [{"name": name, **({"description": target.description} if target.description else {})} for name, target in targets.items()]

    async def post(self, path: str, body: Dict[str, Any]) -> Any:
        """The response, or None when CostKey can't be reached."""
        try:
            return await asyncio.get_running_loop().run_in_executor(None, self.api.post, path, {"runnerId": self.runner_id, **body})
        except Exception as error:  # noqa: BLE001 - the caller tries again
            logger.debug("costkey: %s failed: %s", path, error)
            return None

    async def run(self) -> None:
        failures = 0
        connected = False
        host = socket.gethostname()
        try:
            while True:
                response = await self.post("/eval-runner/poll", {"host": host, "sdk": f"python/{__version__}", "targets": self.names})
                status = response.status_code if response is not None else None
                if status is not None and status < 400:
                    failures = 0
                    if not connected:
                        connected = True
                        self.say(f"Ready to run evals on {', '.join(self.targets)}. Start one from a dataset in the console.")
                    job = _json(response).get("job")
                    if isinstance(job, dict) and job.get("target") in self.targets:
                        await self.run_job(job)
                        continue
                    await asyncio.sleep(_POLL_SECONDS)
                    continue
                # These don't fix themselves; anything else (a deploy, a network blip) does.
                if status in (400, 401, 403, 404):
                    reason = _json(response).get("error") or "this CostKey server doesn't run evals from the console yet; update it"
                    raise RuntimeError(f"costkey.serve_evals() was refused ({status}): {reason}")
                failures += 1
                if failures == 1:
                    logger.warning("costkey: can't reach CostKey for evals%s; retrying", f" ({status})" if status else "")
                await asyncio.sleep(min(_MAX_WAIT_SECONDS, _POLL_SECONDS * 2 ** min(failures, 5)))
        finally:
            await self.post("/eval-runner/poll", {"targets": self.names, "stopping": True})
            self.api.close()

    async def run_job(self, job: Dict[str, Any]) -> None:
        target = self.targets[job["target"]]
        path = f"/eval-jobs/{quote(str(job['id']), safe='')}/update"
        progress: Dict[str, Any] = {}
        cancelled = False

        async def update(state: str, error: Optional[str] = None) -> bool:
            nonlocal cancelled
            response = await self.post(path, {"state": state, **progress, **({"error": error} if error else {})})
            if response is None or response.status_code >= 400:
                return False
            if state == "running" and _json(response).get("state") not in (None, "running"):
                cancelled = True
            return True

        async def finish(state: str, error: Optional[str] = None) -> None:
            for attempt in range(3):
                if await update(state, error):
                    return
                await asyncio.sleep(0.5 * 2 ** attempt)

        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(_HEARTBEAT_SECONDS)
                await update("running")

        loop = asyncio.get_running_loop()
        # Kept, so an update in flight isn't garbage collected.
        updates = [loop.create_task(heartbeat())]

        def started(execution_id: str, total: int) -> None:
            progress.update(executionId=execution_id, total=total)
            updates.append(loop.create_task(update("running")))

        judge = target.judge or self.judge
        self.say(f"Running an eval on {job['target']}")
        try:
            summary = await run_eval_async(
                str(job["datasetId"]),
                _anywhere(target.task),
                score=_anywhere(target.score) if target.score else None,
                judge=_anywhere(judge) if judge else None,
                name=job.get("name") or job["target"],
                configuration={"target": job["target"], **(target.configuration or {})},
                api_token=self.token,
                concurrency=target.concurrency,
                _hooks=_Hooks(started=started, stopped=lambda: cancelled),
            )
        except asyncio.CancelledError:
            updates[0].cancel()
            await finish("failed", "The process running this eval was stopped")
            raise
        except Exception as error:  # noqa: BLE001 - reported in the console; the next eval can still run
            updates[0].cancel()
            logger.warning("costkey: eval on %s failed: %s", job["target"], error)
            await finish("failed", str(error) or type(error).__name__)
            return
        updates[0].cancel()
        if not cancelled:
            await finish("completed")
        self.say(f"Eval on {job['target']}: {summary.passed} of {summary.scored} passed{' (cancelled)' if cancelled else ''}")


def _anywhere(function: Callable[..., Any]) -> Callable[..., Any]:
    """Call a plain or async function without blocking the event loop."""
    if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(getattr(function, "__call__", None)):
        return function

    async def call(*args: Any) -> Any:
        context = contextvars.copy_context()
        result = await asyncio.get_running_loop().run_in_executor(None, functools.partial(context.run, function, *args))
        # Such as lambda item: agent.ask(item.text), where ask is async.
        return await result if inspect.isawaitable(result) else result

    return call


def _json(response: Any) -> Dict[str, Any]:
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 - an error page from a proxy
        return {}
    return body if isinstance(body, dict) else {}
