import sys
import os
import asyncio
import logging
from pathlib import Path

# Force UTF-8 so emoji/box-drawing render on any Windows codepage (e.g. cp1252).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
from dotenv import load_dotenv, set_key
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table

# Always resolve paths relative to this file, not the cwd, so `ml` works anywhere.
_PROJECT_DIR = Path(__file__).parent.resolve()
ENV_FILE = _PROJECT_DIR / ".env"
_LOG_FILE = _PROJECT_DIR / "ml-cli.log"

load_dotenv(ENV_FILE)

logging.basicConfig(
    filename=str(_LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

from orchestrator import MultiAgentOrchestrator, agent_emoji, agent_blurb, _base_name
from agents.api.api_agent import PROVIDERS, key_env, model_env, models_env

console = Console()


def print_header():
    t = Text()
    t.append("  🧠 ML CLI — Multi-Agent CLI  v3.0  ", style="bold cyan")
    console.print(Panel(t, border_style="cyan", expand=False))


def status_handler(event: str, data=None):
    data = data or {}
    if event == "plan_start":
        lead = data.get("lead", "?")
        console.print(f"\n🧭 [bold]{agent_emoji(lead)} {lead}[/bold] (lead) planning sub-tasks ...", end="")

    elif event == "plan_done":
        subtasks = data.get("subtasks", [])
        console.print(" [green]✓[/green]")
        for i, t in enumerate(subtasks):
            console.print(f"   [cyan]#{i}[/cyan] {t}")

    elif event == "dispatch_start":
        count = data.get("count", 0)
        agents = data.get("agents", [])
        label = " + ".join(f"{agent_emoji(a)} {a}" for a in agents)
        console.print(f"\n⚡ [bold]Dispatching[/bold] {count} task(s) across {label} ...")

    elif event == "task_start":
        task_id = data.get("id")
        agent = data.get("agent", "?")
        log_path = data.get("log_path")
        if log_path:
            uri = Path(log_path).resolve().as_uri()
            task_label = f"[link={uri}]task #{task_id}[/link]"
        else:
            task_label = f"task #{task_id}"
        console.print(f"   {agent_emoji(agent)} [dim]{agent}[/dim] → {task_label} ...")

    elif event == "task_done":
        task_id = data.get("id")
        agent = data.get("agent", "?")
        log_path = data.get("log_path")
        if log_path:
            uri = Path(log_path).resolve().as_uri()
            task_label = f"[link={uri}]task #{task_id}[/link]"
        else:
            task_label = f"task #{task_id}"
        if data.get("success"):
            preview = data.get("preview", "")
            p = f' [dim]"{preview}…"[/dim]' if preview else ""
            console.print(f"   {agent_emoji(agent)} {agent} {task_label}: [green]✓[/green]{p}")
        else:
            err = (data.get("error") or "failed")[:70]
            console.print(f"   {agent_emoji(agent)} {agent} {task_label}: [yellow]⚠ {err}[/yellow]")

    elif event == "tool_start":
        agent = data.get("agent", "?")
        tool = data.get("tool", "?")
        args = data.get("arguments", {})
        args_str = ", ".join(f"{k}={v}" for k, v in args.items()) if args else ""
        if len(args_str) > 80:
            args_str = args_str[:77] + "..."
        console.print(f"     {agent_emoji(agent)} [dim]{agent}[/dim] → [bold yellow]Running[/bold yellow] [cyan]{tool}({args_str})[/cyan] ...")

    elif event == "tool_done":
        agent = data.get("agent", "?")
        tool = data.get("tool", "?")
        console.print(f"     {agent_emoji(agent)} [dim]{agent}[/dim] → [green]Ran[/green] [cyan]{tool}[/cyan] ✓")

    elif event == "review_start":
        console.print(f"\n💬 [bold]Cross-review[/bold] — agents check each other ...")

    elif event == "review_done":
        flags = data.get("flags", {})
        if flags:
            for tid, issue in flags.items():
                console.print(f"   [yellow]⚑ task #{tid}[/yellow]: [dim]{issue[:70]}…[/dim]")
        else:
            console.print("   [dim]All agents agree — nothing to fix[/dim]")

    elif event == "repair_start":
        console.print(f"\n🔧 [bold]Repair[/bold] — fixing task #{data.get('id')} [dim]({data.get('issue','')})[/dim]")

    elif event == "repair_done":
        console.print(f"   {agent_emoji(data.get('fixer','?'))} {data.get('fixer')} → [green]fixed task #{data.get('id')} ✓[/green]")

    elif event == "synth_start":
        console.print(f"\n🔀 [bold]{agent_emoji(data.get('lead','?'))} {data.get('lead')}[/bold] synthesizing final answer ...", end="")

    elif event == "synth_done":
        console.print(" [green]✓[/green]")


async def run_prompt(orchestrator: MultiAgentOrchestrator, prompt: str):
    try:
        result = await orchestrator.run(prompt, status_callback=status_handler)
        cost_str = f"${result['api_cost']:.4f}" if result["api_cost"] > 0 else "~$0"
        agents_str = " + ".join(result["agents_used"]) if result["agents_used"] else "none"
        console.print()

        actions = result.get("actions", [])
        if actions:
            console.print("[bold green]🛠️ Actions Completed:[/bold green]")
            for act in actions:
                tool = act.get("tool")
                agent = act.get("agent")
                args = act.get("arguments", {})
                if tool == "write_file":
                    console.print(f"   [green]✓[/green] {agent_emoji(agent)} [dim]{agent}[/dim] written file: [cyan]{args.get('path')}[/cyan]")
                elif tool == "read_file":
                    console.print(f"   [green]✓[/green] {agent_emoji(agent)} [dim]{agent}[/dim] read file: [cyan]{args.get('path')}[/cyan]")
                elif tool == "list_dir":
                    console.print(f"   [green]✓[/green] {agent_emoji(agent)} [dim]{agent}[/dim] listed directory: [cyan]{args.get('path', '.')}[/cyan]")
                elif tool == "run_command":
                    console.print(f"   [green]✓[/green] {agent_emoji(agent)} [dim]{agent}[/dim] ran command: [cyan]'{args.get('command')}'[/cyan]")
                elif tool == "search_web":
                    console.print(f"   [green]✓[/green] {agent_emoji(agent)} [dim]{agent}[/dim] searched web for: [cyan]'{args.get('query')}'[/cyan]")
            console.print()

        console.print("─" * 50)
        console.print(
            f"[bold green]✓[/bold green]  "
            f"[dim]agents:[/dim] {agents_str}  "
            f"[dim]cost:[/dim] {cost_str}  "
            f"[dim]time:[/dim] {result['duration']:.1f}s"
        )
        console.print("─" * 50)
        console.print(result["output"])
        console.print()
    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        logging.exception("Orchestration error")


def print_agents(orchestrator: MultiAgentOrchestrator):
    table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 1))
    table.add_column("", width=2)
    table.add_column("Agent", style="bold")
    table.add_column("Model")
    table.add_column("Role (brief)")
    table.add_column("Status")

    active = orchestrator.active_agents
    for name, agent in orchestrator.api_agents.items():
        is_active = name in active
        is_main = name == orchestrator.main_agent
        status = "[green]● active[/green]" if is_active else "[dim]○ off[/dim]"
        if is_main:
            status += " [magenta](main)[/magenta]"
        if not agent.api_key:
            status += " [red](no key)[/red]"
        row_style = "" if is_active else "dim"
        table.add_row(
            agent_emoji(name), name, agent.default_model,
            agent_blurb(name).split(",")[0], status, style=row_style,
        )

    console.print()
    console.print(table)
    console.print(f"[dim]Providers: {', '.join(PROVIDERS)}. Multi-brain: /model <provider> m1,m2[/dim]\n")


def print_help():
    console.print()
    console.print("[bold cyan]Commands:[/bold cyan]")
    console.print("  [cyan]/agents[/cyan]                              List agents, models, status (★ = main)")
    console.print("  [cyan]/set openrouter tokenrouter[/cyan]          Use only these agents")
    console.print("  [cyan]/main openrouter[/cyan]                     Set the lead agent (plans + synthesizes)")
    console.print("  [cyan]/setkey openrouter sk-xxx[/cyan]            Save an API key (no .env editing needed)")
    console.print("  [cyan]/url custom http://localhost:1234/v1[/cyan]   Set custom API base URL")
    console.print("  [cyan]/model deepseek/deepseek-r1[/cyan]          Set the model for the [magenta]main[/magenta] agent")
    console.print("  [cyan]/model openrouter deepseek/...[/cyan]       Set the model for a specific agent")
    console.print("  [cyan]/model openrouter modelA,modelB[/cyan]      Two models = two independent brains")
    console.print("  [cyan]/help[/cyan]                                Show this help")
    console.print("  [cyan]exit / quit[/cyan]                          Exit\n")
    console.print("[dim]All settings are saved automatically — you never have to edit .env by hand.[/dim]\n")
    console.print("[bold cyan]Agents (API platforms — set a key with /setkey):[/bold cyan]")
    for p, cfg in PROVIDERS.items():
        console.print(f"  {cfg['emoji']} [bold]{p}[/bold] — {cfg['blurb']}")
    console.print()
    console.print("[bold cyan]How the team works:[/bold cyan]")
    console.print("  Plan      → the [magenta]main[/magenta] agent splits your request into independent sub-tasks")
    console.print("  Dispatch  → tasks run in parallel across all agents (one agent can take several)")
    console.print("  Review    → agents read each other's summaries and flag problems")
    console.print("  Repair    → the main agent rewrites any flagged output")
    console.print("  Synthesize→ the main agent merges everything into one final answer\n")


def handle_command(line: str, orchestrator: MultiAgentOrchestrator) -> bool:
    parts = line.strip().split()
    cmd = parts[0].lower()

    if cmd == "/help":
        print_help()
        return True

    if cmd == "/agents":
        print_agents(orchestrator)
        return True

    if cmd == "/set":
        if len(parts) < 2:
            console.print("[yellow]Usage: /set agent1 agent2 ...[/yellow]")
            return True
        requested = [p.lower() for p in parts[1:]]
        bad = [a for a in requested if not orchestrator.get_agent(a)]
        if bad:
            known = sorted(orchestrator.api_agents)
            console.print(f"[yellow]Unknown agents: {', '.join(bad)}[/yellow]")
            console.print(f"[dim]Available: {', '.join(known)}[/dim]")
            return True
        orchestrator.set_active_agents(requested)
        os.environ["ACTIVE_AGENTS"] = ",".join(requested)
        set_key(str(ENV_FILE), "ACTIVE_AGENTS", ",".join(requested))
        console.print(f"[green]Active agents:[/green] {' + '.join(requested)}  [dim](main: {orchestrator.main_agent})[/dim]")
        return True

    if cmd == "/main":
        if len(parts) < 2:
            console.print(f"[yellow]Usage: /main <agent>[/yellow]  [dim](current: {orchestrator.main_agent})[/dim]")
            return True
        name = parts[1].lower()
        if orchestrator.set_main_agent(name):
            os.environ["MAIN_AGENT"] = name
            set_key(str(ENV_FILE), "MAIN_AGENT", name)
            console.print(f"[green]Main agent set to:[/green] {agent_emoji(name)} {name}")
        else:
            console.print(f"[yellow]Unknown agent '{name}'. Available: {', '.join(sorted(orchestrator.api_agents))}[/yellow]")
        return True

    if cmd == "/setkey":
        if len(parts) < 3:
            console.print("[yellow]Usage: /setkey <provider> <api-key>[/yellow]")
            console.print(f"[dim]Providers: {', '.join(PROVIDERS)}[/dim]")
            return True
        provider, api_key = parts[1].lower(), parts[2]
        if provider not in PROVIDERS:
            console.print(f"[yellow]'{provider}' is not a known provider. ({', '.join(PROVIDERS)})[/yellow]")
            return True
        env_var = key_env(provider)
        os.environ[env_var] = api_key
        set_key(str(ENV_FILE), env_var, api_key)
        orchestrator.rebuild_provider(provider)
        if provider not in orchestrator.active_agents:
            orchestrator.active_agents.append(provider)
        console.print(f"[green]API key for {provider} saved and activated.[/green]")
        return True

    if cmd == "/url":
        if len(parts) < 3:
            console.print("[yellow]Usage: /url <provider> <base-url>[/yellow]")
            console.print(f"[dim]Providers: {', '.join(PROVIDERS)}[/dim]")
            return True
        provider, url = parts[1].lower(), parts[2]
        if provider not in PROVIDERS:
            console.print(f"[yellow]'{provider}' is not a known provider. ({', '.join(PROVIDERS)})[/yellow]")
            return True
        env_var = f"{provider.upper()}_BASE_URL"
        os.environ[env_var] = url
        set_key(str(ENV_FILE), env_var, url)
        orchestrator.rebuild_provider(provider)
        console.print(f"[green]Base URL for {provider} set and activated:[/green] {url}")
        return True

    if cmd == "/model":
        if len(parts) < 2:
            console.print("[yellow]Usage:[/yellow]")
            console.print("[dim]Main agent: /model deepseek/deepseek-r1[/dim]")
            console.print("[dim]Specific:   /model openrouter deepseek/deepseek-r1[/dim]")
            console.print("[dim]Brains:     /model openrouter modelA,modelB  → openrouter + openrouter2[/dim]")
            return True

        # Shortcut: `/model <model>` sets the model on the main agent — no provider needed.
        if len(parts) == 2:
            arg = parts[1]
            if _base_name(arg.lower()) in PROVIDERS or arg.lower() in orchestrator.api_agents:
                console.print(f"[yellow]Add a model id: /model {arg.lower()} <model-id>[/yellow]")
                return True
            target = orchestrator.main_agent or (
                orchestrator.active_agents[0] if orchestrator.active_agents else None
            )
            if not target:
                console.print("[yellow]No active agent. Set a key first: /setkey <provider> <key>[/yellow]")
                return True
            agent = orchestrator.api_agents[target]
            agent.default_model = arg
            os.environ[model_env(agent.provider)] = arg
            set_key(str(ENV_FILE), model_env(agent.provider), arg)
            console.print(f"[green]{target} (main) model set to:[/green] {arg}")
            return True

        provider = _base_name(parts[1].lower())
        model_spec = parts[2]
        if provider not in PROVIDERS:
            console.print(f"[yellow]'{parts[1]}' is not a known provider. ({', '.join(PROVIDERS)})[/yellow]")
            return True

        if "," in model_spec:
            models = [m.strip() for m in model_spec.split(",") if m.strip()]
            orchestrator.spawn_multi_model(provider, models)
            os.environ[models_env(provider)] = model_spec
            set_key(str(ENV_FILE), models_env(provider), model_spec)
            slots = [provider] + [f"{provider}{i + 1}" for i in range(1, len(models))]
            console.print(f"[green]Spawned {len(models)} {provider} brains:[/green] {', '.join(slots)}")
            for slot, model in zip(slots, models):
                console.print(f"   [dim]{slot}[/dim] → {model}")
        else:
            agent = orchestrator.api_agents.get(parts[1].lower()) or orchestrator.api_agents.get(provider)
            if not agent:
                console.print(f"[yellow]Slot '{parts[1]}' not found.[/yellow]")
                return True
            agent.default_model = model_spec
            os.environ[model_env(provider)] = model_spec
            set_key(str(ENV_FILE), model_env(provider), model_spec)
            console.print(f"[green]{agent.name} model set to:[/green] {model_spec}")
        return True

    console.print(f"[yellow]Unknown command: {cmd}[/yellow]  [dim](try /help)[/dim]")
    return True


async def main():
    print_header()
    orchestrator = MultiAgentOrchestrator()

    if len(sys.argv) >= 2:
        await run_prompt(orchestrator, " ".join(sys.argv[1:]))
        return

    if not orchestrator.active_agents:
        console.print("[yellow]No active agents.[/yellow] Set a key: [cyan]/setkey openrouter sk-...[/cyan]\n")
    else:
        active_label = " + ".join(f"{agent_emoji(a)} {a}" for a in orchestrator.active_agents)
        console.print(f"[dim]Active: {active_label}  |  main: {orchestrator.main_agent}  |  /help for commands[/dim]\n")

    while True:
        try:
            line = console.input("[bold cyan]ML[/bold cyan] > ").strip()
            if not line:
                continue
            if line.lower() in ("exit", "quit"):
                console.print("[yellow]Goodbye![/yellow]")
                break
            if line.startswith("/"):
                handle_command(line, orchestrator)
            else:
                await run_prompt(orchestrator, line)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break


def main_entry():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main_entry()
