# 🧠 ML CLI — Multi-Agent AI Orchestrator v3.0

ML CLI is a powerful, terminal-first multi-agent AI orchestration system designed to coordinate teams of independent LLMs in parallel. It handles complex, multi-step tasks by decomposing requests, executing subtasks concurrently with local filesystem and command tools, performing peer cross-review, and synthesizing final answers.

---

## ✨ Features

- **Multi-Agent Decomposed Execution**: Decomposes any request into independent subtasks and dispatches them across active agents (round-robin) in parallel.
- **Local Tool-Calling (Agentic Coding)**: Equipped with filesystem (`read_file`, `write_file`, `list_dir`), shell command execution (`run_command`), and web searching (`search_web`).
- **Robust Failover & Retry Mechanisms**:
  - **Planner Failover**: If the designated lead agent fails during planning, it falls back to other healthy active agents.
  - **Synthesizer Failover**: If the lead agent fails during synthesis, another active agent handles it.
  - **Subtask Retry**: If a subtask fails on an agent, it is automatically rescheduled and retried on a different healthy agent (up to 2 times).
- **Clickable Terminal Task Logs**: Each running task creates a log file under `.ml_tasks/`. The CLI uses Rich terminal hyperlinks so you can `Ctrl+Click` / `Cmd+Click` the task names in your console to view the detailed logs.
- **Live Tool Progress**: Displays real-time tool execution status (e.g. `Running write_file(...) ...` and `Ran write_file ✓`) for parallel agents.
- **Custom Endpoints & Keys**: Run any OpenAI-compatible API endpoint (Ollama, LM Studio, custom gateways) by setting the custom base URL and API keys in your `.env` or using the `/url` command.

---

## 🚀 Installation & Universal Setup

To run `ML` globally on any machine by simply typing `ml` in your terminal, follow these steps:

### 1. Clone & Navigate
```bash
git clone <your-repo-url>
cd ml-cli
```

### 2. Global Command Registration
Choose one of the following methods to install the CLI globally:

#### Method A: Python pip install (Recommended)
Run an editable installation in python. This automatically generates a globally accessible `ML` command pointing to the project:
```bash
pip install -e .
```
*(Make sure your Python `Scripts/` folder is in your system's PATH variable)*

#### Method B: Add Directory to PATH (Windows cmd/powershell)
Add the directory containing the project directly to your system's `PATH` environment variable. The CLI will resolve the global executable batch file `ML.cmd`.

---

## ⚙️ Configuration (`.env`)

Create a `.env` file in the project root directory. Do **not** commit this file to GitHub as it contains private API credentials. 

Use the following template:

```env
# ── API Keys ────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY=sk-or-v1-your-key-here
TOKENROUTER_API_KEY=your-tokenrouter-key-here
CUSTOM_API_KEY=your-custom-key-here (optional)

# ── Base Model Configurations ───────────────────────────────────────────────
OPENROUTER_MODEL=deepseek/deepseek-chat
TOKENROUTER_MODEL=auto
CUSTOM_MODEL=llama3 (optional)

# ── Custom Base URLs ────────────────────────────────────────────────────────
# Customize base URLs for local LLM servers (like Ollama, LM Studio, etc.)
# CUSTOM_BASE_URL=http://localhost:11434/v1
```

---

## 🛠️ CLI Commands & Usage

Start the interactive CLI:
```bash
ml
```

Once inside the CLI, you can use these commands to configure the orchestration:
* `/agents` - List active agents, models, key status, and main lead designation.
* `/url <provider> <url>` - Set and save the base URL for a provider (e.g. `/url custom http://localhost:11434/v1`).
* `/setkey <provider> <key>` - Save and activate an API key for a provider.
* `/model <provider> <model>` - Set the default model for a provider.
* `/model <provider> m1,m2,m3` - Spawns 3 independent brains for that provider (tokenrouter, tokenrouter2, tokenrouter3).
* `/main <agent>` - Designate the lead planning & synthesizing agent.
* `/set agent1 agent2 ...` - Specify which agents to use in the active team.
* `/help` - Show command help.
