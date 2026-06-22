import os
import json
import asyncio
import logging
from pathlib import Path
import httpx

logger = logging.getLogger("mlcli.tools")

# ── Tool schemas for OpenAI-compatible completions ─────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with specific content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file path (absolute or relative to workspace)."
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete content to write into the file."
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file path to read."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The directory path (default is '.')."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command on the local machine and return stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to run."
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web to collect information on a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to execute."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# ── Local execution functions ───────────────────────────────────────────────────

async def execute_write_file(path: str, content: str) -> str:
    try:
        p = Path(path)
        # Create directories if they do not exist
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding='utf-8')
        return f"Successfully wrote {len(content)} characters to {path}"
    except Exception as e:
        logger.error(f"Error in write_file: {e}")
        return f"Error writing file: {e}"


async def execute_read_file(path: str) -> str:
    try:
        p = Path(path)
        if not p.exists():
            return f"Error: File {path} does not exist."
        if p.is_dir():
            return f"Error: {path} is a directory. Use list_dir to view it."
        content = p.read_text(encoding='utf-8')
        return content
    except Exception as e:
        logger.error(f"Error in read_file: {e}")
        return f"Error reading file: {e}"


async def execute_list_dir(path: str = ".") -> str:
    try:
        p = Path(path)
        if not p.exists():
            return f"Error: Path {path} does not exist."
        if not p.is_dir():
            return f"Error: {path} is not a directory."
        items = []
        for child in p.iterdir():
            t = "DIR " if child.is_dir() else "FILE"
            items.append(f"[{t}] {child.name}")
        return "\n".join(items) if items else "(empty directory)"
    except Exception as e:
        logger.error(f"Error in list_dir: {e}")
        return f"Error listing directory: {e}"


async def execute_run_command(command: str) -> str:
    try:
        # Run sub-process in a shell
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        out = stdout.decode('utf-8', errors='replace')
        err = stderr.decode('utf-8', errors='replace')
        return f"STDOUT:\n{out}\nSTDERR:\n{err}\nExit Code: {process.returncode}"
    except Exception as e:
        logger.error(f"Error in run_command: {e}")
        return f"Error executing command: {e}"


async def execute_search_web(query: str) -> str:
    try:
        import urllib.parse
        import re
        encoded_query = urllib.parse.quote(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, headers=headers)
            if response.status_code != 200:
                return f"Search failed with HTTP status {response.status_code}"
                
            html = response.text
            titles = re.findall(r'<a class="result__a"[^>]*>(.*?)</a>', html, re.DOTALL)
            snippets = re.findall(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL)
            
            results = []
            for i in range(min(len(titles), 5)):
                title = re.sub(r'<[^>]+>', '', titles[i]).strip()
                snippet = re.sub(r'<[^>]+>', '', snippets[i]).strip()
                results.append(f"[{i+1}] Title: {title}\n    Snippet: {snippet}")
                
            if not results:
                return "No search results found."
            return "\n\n".join(results)
    except Exception as e:
        logger.error(f"Error in search_web: {e}")
        return f"Error performing web search: {e}"


async def execute_tool(name: str, arguments: dict) -> str:
    """Dispatches tool execution to the appropriate handler."""
    logger.info(f"Executing tool '{name}' with arguments: {arguments}")
    if name == "write_file":
        return await execute_write_file(arguments.get("path"), arguments.get("content"))
    elif name == "read_file":
        return await execute_read_file(arguments.get("path"))
    elif name == "list_dir":
        return await execute_list_dir(arguments.get("path", "."))
    elif name == "run_command":
        return await execute_run_command(arguments.get("command"))
    elif name == "search_web":
        return await execute_search_web(arguments.get("query"))
    else:
        return f"Error: Tool '{name}' is not supported."
