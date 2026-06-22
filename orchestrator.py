"""
ML CLI — Multi-Agent Orchestrator (API-only, true parallel)

Agents are independent, OpenAI-compatible API brains (OpenRouter, AgentRouter,
TokenRouter, …). One agent is designated the MAIN AGENT; it leads.

Flow (multi-agent):
  1. Plan      — main agent decomposes the request into N independent sub-tasks
  2. Dispatch  — sub-tasks are spread across all active agents and run
                 concurrently; a single agent may run several tasks at once
  3. Review    — agents read compact summaries of every result and flag concrete
                 problems (by task id)
  4. Repair    — main agent rewrites any flagged output
  5. Synthesize— main agent merges all results into one final answer

Single active agent (or a 1-task plan): direct answer, no overhead.
"""

import os
import re
import json
import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

from optimizer.token_manager import TokenManager
from agents.api.api_agent import (
    APIAgent, PROVIDERS, key_env, models_env, provider_has_key,
)

logger = logging.getLogger("mlcli.orchestrator")

# Max sub-tasks a single request is split into, and max simultaneous API calls.
MAX_SUBTASKS = int(os.getenv("MAX_SUBTASKS", "8"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "6"))

_PROBLEM_SIGNALS = {
    "bug", "error", "broken", "incorrect", "wrong", "fails", "missing",
    "incomplete", "not working", "doesn't work", "won't work", "issue",
    "problem", "fix", "needs fixing", "undefined", "exception", "crash",
    "invalid", "syntax error", "hallucin",
}


def _base_name(name: str) -> str:
    """openrouter2 -> openrouter."""
    return re.sub(r"\d+$", "", name)


def agent_emoji(name: str) -> str:
    base = _base_name(name)
    return PROVIDERS.get(base, {}).get("emoji", "▸")


def agent_blurb(name: str) -> str:
    base = _base_name(name)
    return PROVIDERS.get(base, {}).get("blurb", "general AI")


# ── Team-message format (compact, token-efficient handoff) ───────────────────────

_TEAM_TAG = "---TEAM MESSAGE---"
_TEAM_END = "---END---"

_TEAM_SUFFIX = f"""

{_TEAM_TAG}
After your work above, write exactly 3 short lines (label: value), nothing else:
BUILT: one sentence on what you produced
DECISION: the key choice you made and why
CONCERN: one specific risk/gap for teammates (or "none")
{_TEAM_END}
"""


def _split_work(raw: str) -> tuple[str, str]:
    if _TEAM_TAG in raw:
        work, _, tail = raw.partition(_TEAM_TAG)
        msg = tail.split(_TEAM_END)[0].strip() if _TEAM_END in tail else tail.strip()
        return work.strip(), msg
    return raw.strip(), ""


def _has_problem(text: str) -> bool:
    low = text.lower()
    return any(sig in low for sig in _PROBLEM_SIGNALS)


# ── Prompt builders ──────────────────────────────────────────────────────────────

def _plan_prompt(user_prompt: str, n_agents: int) -> str:
    return (
        "You are the lead coordinator of a multi-agent AI team.\n"
        f"There are {n_agents} independent agents that work in parallel.\n\n"
        f"USER REQUEST:\n{user_prompt}\n\n"
        "Break this request into independent sub-tasks that together fully solve it. "
        "Each sub-task must stand on its own (no sub-task may depend on another's output). "
        f"Use as few sub-tasks as the work needs — between 1 and {MAX_SUBTASKS}. "
        "If the request is simple, return a single sub-task.\n\n"
        'Reply with ONLY a JSON array of strings, e.g. ["do X", "research Y"]. '
        "No markdown, no commentary."
    )


def _parse_plan(text: str, fallback: str) -> list[str]:
    """Extract a JSON array of sub-task strings; fall back to the whole prompt."""
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            tasks = []
            for item in data:
                if isinstance(item, str) and item.strip():
                    tasks.append(item.strip())
                elif isinstance(item, dict):
                    val = item.get("task") or item.get("subtask") or item.get("description")
                    if val:
                        tasks.append(str(val).strip())
            if tasks:
                return tasks[:MAX_SUBTASKS]
        except json.JSONDecodeError:
            logger.warning("Plan JSON parse failed — using single-task fallback")
    return [fallback]


def _review_prompt(user_prompt: str, my_task: str, summaries: str) -> str:
    return (
        f"Overall request: {user_prompt}\n\n"
        f"Your sub-task was: {my_task}\n\n"
        f"Your teammates' brief updates (by task id):\n{summaries}\n\n"
        "Looking only at these updates, is there a concrete problem in any task? "
        "If yes, reply: 'TASK <id>: <the specific issue>'. "
        "If everything looks solid, reply exactly: 'Looks good.'"
    )


def _repair_prompt(user_prompt: str, sub_task: str, work: str, issue: str) -> str:
    return (
        "You are a senior reviewer fixing a teammate's output.\n\n"
        f"Original request: {user_prompt}\n"
        f"Sub-task: {sub_task}\n\n"
        f"Current output:\n{work}\n\n"
        f"Problem flagged by the team:\n{issue}\n\n"
        "Produce the corrected, complete output for this sub-task. "
        "Output only the fixed result — no commentary."
    )


def _synth_prompt(user_prompt: str, results: list) -> str:
    parts = "\n\n".join(
        f"[{r['agent']}] (sub-task: {r['task']})\n{r['work']}"
        for r in results
    )
    return (
        "You are the final synthesizer for a multi-agent AI team.\n\n"
        f'Original request: "{user_prompt}"\n\n'
        f"Agent results:\n{parts}\n\n"
        "Merge these into one clear, complete, well-structured final answer. "
        "Take the best of each, resolve overlaps, and write directly to the user. "
        "Do not mention the agents or this process."
    )


# ── Orchestrator ─────────────────────────────────────────────────────────────────

class MultiAgentOrchestrator:
    def __init__(self):
        self.token_manager = TokenManager()
        self.api_agents: dict[str, APIAgent] = {}

        # Build base agents + any multi-model "brains" declared in .env.
        for provider in PROVIDERS:
            self._build_provider_slots(provider)

        raw = os.getenv("ACTIVE_AGENTS", "auto").strip().strip("'\"").lower()
        if raw == "auto":
            self.active_agents = self._auto_detect_agents()
        else:
            self.active_agents = [
                a.strip() for a in raw.split(",") if a.strip() and a.strip() in self.api_agents
            ]
        if not self.active_agents:
            self.active_agents = self._auto_detect_agents()

        # Main agent: explicit env, else first active.
        main = os.getenv("MAIN_AGENT", "").strip().strip("'\"").lower()
        self.main_agent = main if main in self.api_agents else (
            self.active_agents[0] if self.active_agents else None
        )

    # ── Slot construction ────────────────────────────────────────────────────────

    def _build_provider_slots(self, provider: str):
        """Create the base agent, plus extra brains from <PROVIDER>_MODELS."""
        models_str = os.getenv(models_env(provider), "").strip()
        if models_str:
            models = [m.strip() for m in models_str.split(",") if m.strip()]
            for i, model in enumerate(models):
                slot = provider if i == 0 else f"{provider}{i + 1}"
                self.api_agents[slot] = APIAgent(
                    slot, provider, self.token_manager, default_model=model
                )
        else:
            self.api_agents[provider] = APIAgent(provider, provider, self.token_manager)

    def spawn_multi_model(self, provider: str, models: list):
        """/model <provider> m1,m2 -> independent brains provider, provider2, …"""
        # Drop existing slots for this provider, then rebuild.
        for slot in [s for s in self.api_agents if _base_name(s) == provider]:
            self.api_agents.pop(slot, None)
            if slot in self.active_agents:
                self.active_agents.remove(slot)

        for i, model in enumerate(models):
            slot = provider if i == 0 else f"{provider}{i + 1}"
            self.api_agents[slot] = APIAgent(
                slot, provider, self.token_manager, default_model=model
            )
            if slot not in self.active_agents:
                self.active_agents.append(slot)

    def rebuild_provider(self, provider: str):
        """Re-instantiate a provider's slots (e.g. after a new key is saved)."""
        for slot in [s for s in self.api_agents if _base_name(s) == provider]:
            self.api_agents.pop(slot, None)
        self._build_provider_slots(provider)

    def _auto_detect_agents(self) -> list:
        """Activate every slot whose provider has an API key set."""
        active = [
            slot for slot in self.api_agents
            if provider_has_key(_base_name(slot))
        ]
        return active

    # ── Accessors ──────────────────────────────────────────────────────────────

    def get_agent(self, name: str) -> APIAgent | None:
        return self.api_agents.get(name)

    def set_active_agents(self, agents: list):
        self.active_agents = [a for a in agents if self.get_agent(a)]
        if self.main_agent not in self.active_agents and self.active_agents:
            self.main_agent = self.active_agents[0]

    def set_main_agent(self, name: str) -> bool:
        if name in self.api_agents:
            self.main_agent = name
            if name not in self.active_agents:
                self.active_agents.append(name)
            return True
        return False

    def _lead(self, available: list) -> str | None:
        """The agent that plans/repairs/synthesizes — main if usable, else first."""
        if self.main_agent and self.main_agent in available:
            return self.main_agent
        return available[0] if available else None

    async def _call(self, name: str, prompt: str, **kwargs) -> dict:
        agent = self.get_agent(name)
        if not agent:
            return {"success": False, "output": f"Unknown agent: {name}", "cost": 0.0}
        return await agent.call(prompt, **kwargs)

    # ── Step 1: Plan ─────────────────────────────────────────────────────────────

    async def plan(self, user_prompt: str, lead: str, n_agents: int) -> list[str] | None:
        result = await self._call(lead, _plan_prompt(user_prompt, n_agents))
        if result.get("success") and result.get("output"):
            parsed = _parse_plan(result["output"], fallback="")
            if parsed:
                return parsed
        return None

    # ── Step 2: Dispatch (many tasks → any agent, concurrent) ────────────────────

    async def dispatch(self, user_prompt: str, subtasks_or_tasks: list, agents: list = None,
                       status_callback=None) -> list[dict]:
        tasks_dir = Path(__file__).parent.resolve() / ".ml_tasks"
        tasks_dir.mkdir(exist_ok=True)

        if agents is not None:
            subtasks = subtasks_or_tasks
            tasks_to_run = [
                {"id": i, "task": sub_task, "agent": agents[i % len(agents)]}
                for i, sub_task in enumerate(subtasks)
            ]
            multi = len(subtasks) > 1
        else:
            tasks_to_run = subtasks_or_tasks
            unique_ids = {t["id"] for t in tasks_to_run}
            multi = len(unique_ids) > 1 or max(unique_ids, default=0) > 0

        sem = asyncio.Semaphore(MAX_CONCURRENCY)
        suffix = _TEAM_SUFFIX if multi else ""

        async def run_task(task_id: int, sub_task: str, agent_name: str):
            prompt = (
                f"Overall request: {user_prompt}\n\nYour sub-task: {sub_task}{suffix}"
                if multi else f"{sub_task}{suffix}"
            )
            log_file = tasks_dir / f"task_{task_id}_{agent_name}.txt"
            log_path_str = str(log_file)

            try:
                log_file.write_text(
                    f"Task ID: #{task_id}\n"
                    f"Agent: {agent_name}\n"
                    f"Status: RUNNING\n"
                    f"Started: {datetime.now(timezone.utc).isoformat()}\n"
                    f"Task: {sub_task}\n",
                    encoding="utf-8"
                )
            except Exception as e:
                logger.error(f"Failed to write initial task log: {e}")

            if status_callback:
                status_callback("task_start", {
                    "id": task_id,
                    "agent": agent_name,
                    "task": sub_task,
                    "log_path": log_path_str
                })

            async with sem:
                result = await self._call(agent_name, prompt, enable_tools=True, status_callback=status_callback)

            work, msg = _split_work(result.get("output", "")) if result.get("success") else ("", "")
            entry = {
                "id": task_id,
                "agent": agent_name,
                "task": sub_task,
                "work": work,
                "message": msg,
                "success": result.get("success", False),
                "error": None if result.get("success") else result.get("output", "failed"),
            }

            status_str = "SUCCESS" if entry["success"] else "FAILED"
            details = work if entry["success"] else (entry["error"] or "Unknown error")
            try:
                log_file.write_text(
                    f"Task ID: #{task_id}\n"
                    f"Agent: {agent_name}\n"
                    f"Status: {status_str}\n"
                    f"Finished: {datetime.now(timezone.utc).isoformat()}\n"
                    f"Task: {sub_task}\n\n"
                    f"--- Output ---\n"
                    f"{details}\n",
                    encoding="utf-8"
                )
            except Exception as e:
                logger.error(f"Failed to update task log: {e}")

            if status_callback:
                status_callback("task_done", {
                    "id": task_id,
                    "agent": agent_name,
                    "success": entry["success"],
                    "preview": work[:60].replace("\n", " ").strip(),
                    "error": entry["error"],
                    "log_path": log_path_str
                })
            return entry

        coros = [
            run_task(t["id"], t["task"], t["agent"])
            for t in tasks_to_run
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)

        clean = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Dispatch exception: {r}")
                continue
            clean.append(r)
        return clean

    # ── Step 3: Cross-review (compact summaries only) ────────────────────────────

    async def cross_review(self, user_prompt: str, results: list, agents: list) -> dict:
        ok = [r for r in results if r["success"]]
        if len(ok) < 2:
            return {}

        summaries = "\n\n".join(
            f"TASK {r['id']} [{r['agent']}] — {r['task']}\n{r['message'] or '(no summary)'}"
            for r in ok
        )

        reviewers = list({r["agent"] for r in ok})  # one review per distinct agent
        task_by_agent = {r["agent"]: r["task"] for r in ok}

        async def review_one(agent_name: str):
            prompt = _review_prompt(user_prompt, task_by_agent.get(agent_name, ""), summaries)
            return agent_name, await self._call(agent_name, prompt)

        raw = await asyncio.gather(*(review_one(a) for a in reviewers), return_exceptions=True)

        flags: dict[int, str] = {}
        for item in raw:
            if isinstance(item, Exception):
                continue
            _, result = item
            text = (result.get("output") or "").strip()
            if not result.get("success"):
                continue
            if text.lower().rstrip(".") in ("looks good", "nothing to add", ""):
                continue
            if not _has_problem(text):
                continue
            # Map "TASK <id>: ..." to the flagged task; default to first task.
            m = re.search(r"task\s*#?\s*(\d+)", text, re.IGNORECASE)
            tid = int(m.group(1)) if m else (ok[0]["id"])
            flags[tid] = text
        return flags

    # ── Step 4: Repair ───────────────────────────────────────────────────────────

    async def repair(self, user_prompt: str, results: list, flags: dict,
                     lead: str, status_callback=None) -> list:
        by_id = {r["id"]: r for r in results}
        for tid, issue in flags.items():
            target = by_id.get(tid)
            if not target or not target["success"]:
                continue
            if status_callback:
                status_callback("repair_start", {"id": tid, "agent": target["agent"], "issue": issue[:80]})
            result = await self._call(lead, _repair_prompt(
                user_prompt, target["task"], target["work"], issue
            ))
            if result.get("success") and result.get("output"):
                work, _ = _split_work(result["output"])
                target["work"] = work
                if status_callback:
                    status_callback("repair_done", {"id": tid, "fixer": lead})
            else:
                logger.warning(f"Repair of task {tid} by {lead} failed")
        return results

    # ── Step 5: Synthesize ───────────────────────────────────────────────────────

    async def synthesize(self, user_prompt: str, results: list, lead: str) -> str | None:
        ok = [r for r in results if r["success"] and r["work"]]
        if not ok:
            return ""
        if len(ok) == 1:
            return ok[0]["work"]
        result = await self._call(lead, _synth_prompt(user_prompt, ok))
        if result.get("success") and result.get("output"):
            return result["output"]
        return None

    # ── Main entry ───────────────────────────────────────────────────────────────

    async def run(self, prompt: str, status_callback=None) -> dict:
        start = datetime.now(timezone.utc)
        self.token_manager.reset()

        agents = [a for a in self.active_agents if self.get_agent(a)]

        run_actions = []
        outer_callback = status_callback
        def status_callback(event, data=None):
            if event == "tool_done" and data:
                run_actions.append(data)
            if outer_callback:
                outer_callback(event, data)

        def _finish(output, results):
            return {
                "output": output,
                "api_cost": self.token_manager.total_cost_usd,
                "duration": (datetime.now(timezone.utc) - start).total_seconds(),
                "agents_used": sorted({r["agent"] for r in results if r["success"]}),
                "subtasks": [{"id": r["id"], "agent": r["agent"], "task": r["task"]} for r in results],
                "actions": run_actions,
            }

        if not agents:
            return _finish(
                "No active agents. Set a key with /setkey <provider> <key> and /set <agent>.",
                [],
            )

        lead = self._lead(agents)

        # Single agent → direct answer, no orchestration overhead.
        if len(agents) == 1:
            tasks_dir = Path(__file__).parent.resolve() / ".ml_tasks"
            tasks_dir.mkdir(exist_ok=True)
            log_file = tasks_dir / f"task_0_{agents[0]}.txt"
            log_path_str = str(log_file)

            try:
                log_file.write_text(
                    f"Task ID: #0 (Single Agent Run)\n"
                    f"Agent: {agents[0]}\n"
                    f"Status: RUNNING\n"
                    f"Started: {datetime.now(timezone.utc).isoformat()}\n"
                    f"Task: {prompt}\n",
                    encoding="utf-8"
                )
            except Exception as e:
                logger.error(f"Failed to write single task log: {e}")

            if status_callback:
                status_callback("task_start", {
                    "id": 0,
                    "agent": agents[0],
                    "task": prompt,
                    "log_path": log_path_str
                })

            result = await self._call(agents[0], prompt, enable_tools=True, status_callback=status_callback)
            success = result.get("success", False)
            output = result.get("output", "")

            try:
                status_str = "SUCCESS" if success else "FAILED"
                log_file.write_text(
                    f"Task ID: #0 (Single Agent Run)\n"
                    f"Agent: {agents[0]}\n"
                    f"Status: {status_str}\n"
                    f"Finished: {datetime.now(timezone.utc).isoformat()}\n"
                    f"Task: {prompt}\n\n"
                    f"--- Output ---\n"
                    f"{output}\n",
                    encoding="utf-8"
                )
            except Exception as e:
                logger.error(f"Failed to update single task log: {e}")

            if status_callback:
                status_callback("task_done", {
                    "id": 0,
                    "agent": agents[0],
                    "success": success,
                    "preview": output[:60].replace("\n", " ").strip(),
                    "error": None if success else output,
                    "log_path": log_path_str
                })

            entry = {
                "id": 0,
                "agent": agents[0],
                "task": prompt,
                "work": output if success else "",
                "success": success,
            }
            out = entry["work"] or f"Agent failed: {result.get('output', 'unknown error')}"
            return _finish(out, [entry])

        # 1. Plan
        if status_callback:
            status_callback("plan_start", {"lead": lead, "agents": agents})

        subtasks = None
        lead_candidates = [lead] + [a for a in agents if a != lead]
        for candidate in lead_candidates:
            subtasks = await self.plan(prompt, candidate, len(agents))
            if subtasks:
                lead = candidate
                break

        if not subtasks:
            logger.warning("All agents failed to plan — single-task fallback")
            subtasks = [prompt]

        if status_callback:
            status_callback("plan_done", {"subtasks": subtasks})

        # 2. Dispatch (parallel)
        if status_callback:
            status_callback("dispatch_start", {"count": len(subtasks), "agents": agents})

        tasks_to_run = [
            {"id": i, "task": sub_task, "agent": agents[i % len(agents)]}
            for i, sub_task in enumerate(subtasks)
        ]
        results = await self.dispatch(prompt, tasks_to_run, status_callback=status_callback)

        max_retries = 2
        for attempt in range(max_retries):
            failed_indices = [i for i, r in enumerate(results) if not r["success"]]
            if not failed_indices:
                break

            retry_tasks = []
            for idx in failed_indices:
                failed_entry = results[idx]
                task_id = failed_entry["id"]
                failed_agent = failed_entry["agent"]

                candidates = [a for a in agents if a != failed_agent]
                if not candidates:
                    candidates = [failed_agent]

                next_agent = candidates[attempt % len(candidates)]
                logger.info(f"Retrying sub-task #{task_id} (previously failed on {failed_agent}) on {next_agent} (attempt {attempt+1})")

                retry_tasks.append({
                    "id": task_id,
                    "task": failed_entry["task"],
                    "agent": next_agent
                })

            if retry_tasks:
                if status_callback:
                    status_callback("dispatch_start", {"count": len(retry_tasks), "agents": list({t["agent"] for t in retry_tasks})})
                retry_results = await self.dispatch(prompt, retry_tasks, status_callback=status_callback)

                for r_res in retry_results:
                    for i, r in enumerate(results):
                        if r["id"] == r_res["id"]:
                            results[i] = r_res
                            break

        if status_callback:
            status_callback("dispatch_done", {})

        if not any(r["success"] for r in results):
            errs = "\n".join(f"[{r['agent']}] {r['error']}" for r in results)
            return _finish(f"All agents failed:\n{errs}", results)

        # 3 + 4. Review and repair (only when there's something to compare)
        if len(subtasks) > 1:
            if status_callback:
                status_callback("review_start", {})
            flags = await self.cross_review(prompt, results, agents)
            if status_callback:
                status_callback("review_done", {"flags": flags})
            if flags:
                results = await self.repair(prompt, results, flags, lead, status_callback)

        # 5. Synthesize
        final = None
        if len([r for r in results if r["success"]]) > 1:
            if status_callback:
                status_callback("synth_start", {"lead": lead})

            synth_candidates = [lead] + [a for a in agents if a != lead]
            for candidate in synth_candidates:
                final = await self.synthesize(prompt, results, candidate)
                if final:
                    break

            if not final:
                logger.warning("All agents failed to synthesize — stitching outputs")
                final = "\n\n".join(r["work"] for r in results if r["success"])

            if status_callback:
                status_callback("synth_done", {})
        else:
            final = next((r["work"] for r in results if r["success"]), "")

        return _finish(final, results)
