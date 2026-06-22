# 🧠 ML CLI — Multi-Agent AI Orchestrator

ML CLI is a terminal-first multi-agent AI system that coordinates a team of
independent LLMs **in parallel**. It decomposes a request into subtasks, runs
them concurrently across agents (with local filesystem + command tools),
cross-reviews the results, repairs problems, and synthesizes one final answer.

Once installed, just type **`ml`** (or `ML`) from **any folder** to start.

---

## ✨ Features

- **Multi-agent parallel execution** — decomposes any request into independent
  subtasks and dispatches them across active agents (round-robin), concurrently.
- **Local tool-calling (agentic coding)** — agents can use the filesystem
  (`read_file`, `write_file`, `list_dir`), run shell commands (`run_command`),
  and search the web (`search_web`).
- **Robust failover & retry** — planner/synthesizer fall back to healthy agents,
  and failed subtasks are retried on a different agent (up to 2×).
- **Clickable task logs** — each task writes a log under `.ml_tasks/`; `Ctrl/Cmd+Click`
  the task name in your terminal to open it.
- **Live tool progress** — real-time `Running write_file(...) …` / `Ran write_file ✓`.
- **Custom endpoints & keys** — works with any OpenAI-compatible endpoint
  (OpenRouter, TokenRouter, Ollama, LM Studio, custom gateways) via `/url` and `/setkey`.
- **Lightweight, pure-Python install** — no compiler, no Rust toolchain. Installs
  in seconds on PCs, servers, and even **Android (Termux)**.

---

## 📦 Requirements

- **Python 3.8+** (check with `python --version`)
- **git** (to clone the repo)

That's it. Dependencies are **pure-Python** (`rich`, `python-dotenv`, `httpx`) —
no C/Rust compiler or build toolchain required, so installs never need to compile
anything.

---

## 🚀 Install (type `ml` from anywhere)

### 1. Clone the repo
```bash
git clone https://github.com/Ronyah390/ML-CLI.git
cd ML-CLI
```

### 2. Install it globally
This registers a global `ml` / `ML` command that you can run from **any path**:

```bash
pip install -e .
```

> **Why `-e` (editable)?** The command stays linked to this folder, so a future
> `git pull` updates your tool instantly — no reinstall needed.

### 3. Run it — from any directory
```bash
ml
```
On Windows you can also type `ML`. That's it. 🎉

<details>
<summary><b>⚠️ "command not found: ml" after install?</b></summary>

Python installed the command into a **Scripts** folder that must be on your
`PATH`. pip usually prints this during install (a yellow note like
*"The script ml is installed in '…' which is not on PATH"*) — add **that exact
folder** to your PATH and open a new terminal.

If you missed it, print the likely locations:

```bash
# system install location
python -c "import sysconfig; print(sysconfig.get_path('scripts'))"
# per-user install location (most common on Windows without admin)
python -c "import sysconfig,os; print(sysconfig.get_path('scripts','nt_user' if os.name=='nt' else 'posix_user'))"
```

- **Windows:** add the folder (e.g. `C:\Users\You\AppData\Roaming\Python\Python3xx\Scripts`)
  to your **PATH** environment variable, then reopen the terminal.
- **macOS/Linux:** add it to your shell profile (`~/.bashrc` / `~/.zshrc`):
  `export PATH="$PATH:$(python -c 'import sysconfig;print(sysconfig.get_path("scripts"))')"`

**No-install fallback:** you can always run it directly from the project folder:
```bash
python main.py
```
</details>

To **uninstall** later: `pip uninstall ml-cli`.

### 📱 Android (Termux)

Because the dependencies are pure-Python, the normal steps just work on a phone —
no `rust`, `libgc`, or proot needed:

```bash
pkg install python git -y
git clone https://github.com/Ronyah390/ML-CLI.git
cd ML-CLI
pip install -e .
ml
```

### Optional: exact token counts

Cost is shown using a fast built-in estimate. For precise token counts, install
the optional `tiktoken` extra (needs a compiler — fine on PCs, skip on Termux):

```bash
pip install -e ".[tokens]"
```

---

## 🔑 Configure (no file editing required)

You can set everything from **inside the CLI** — keys and models are saved
automatically, so you never have to touch `.env`:

```text
ml                                        # launch
ML > /setkey openrouter sk-or-v1-...      # paste your key (saved + activated)
ML > /model deepseek/deepseek-chat        # set the main agent's model
ML > Build me a FastAPI todo app          # ask anything
```

Prefer a file? Create a `.env` in the project root instead (never commit it):

```env
# API keys
OPENROUTER_API_KEY=sk-or-v1-your-key-here
TOKENROUTER_API_KEY=your-tokenrouter-key-here
CUSTOM_API_KEY=your-custom-key-here          # optional

# Default models
OPENROUTER_MODEL=deepseek/deepseek-chat
TOKENROUTER_MODEL=auto
CUSTOM_MODEL=llama3                          # optional

# Custom / local endpoints (Ollama, LM Studio, gateways…)
# CUSTOM_BASE_URL=http://localhost:11434/v1
```

---

## 🛠️ Commands

Inside the CLI:

| Command | Description |
|---|---|
| `/agents` | List active agents, models, key status, and the main (lead) agent |
| `/setkey <provider> <key>` | Save and activate an API key |
| `/url <provider> <url>` | Set a provider's base URL (e.g. `/url custom http://localhost:11434/v1`) |
| `/model <model>` | Set the model for the **main** agent |
| `/model <provider> <model>` | Set the model for a specific provider |
| `/model <provider> m1,m2,m3` | Spawn independent brains (`provider`, `provider2`, `provider3`) |
| `/main <agent>` | Choose the lead planning + synthesizing agent |
| `/set <agent> [agent...]` | Choose which agents are active |
| `/help` | Show command help |
| `exit` / `quit` | Leave |

One-shot (non-interactive) mode:

```bash
ml "Summarize the latest changes in our repo and suggest next steps"
```

---

## 🧩 How it works

When more than one agent is active, every request flows through five phases:

```
YOU ─► 1. PLAN      main agent splits the request into independent subtasks
       2. DISPATCH  subtasks run in parallel across agents (one agent can take several)
       3. REVIEW    agents read each other's summaries and flag problems
       4. REPAIR    main agent fixes flagged work
       5. SYNTH     main agent merges everything ─► final answer ─► YOU
```

A single active agent (or a one-subtask plan) answers directly, with no overhead.

---

## 💡 Tips

- Pick a **fast** model for the main agent (`/main`) — it runs the plan + synth on
  every request, so a slow reasoning model there makes the whole run feel slow.
- Give one provider several models with `/model openrouter a,b` to run multiple
  independent "brains" in parallel.
