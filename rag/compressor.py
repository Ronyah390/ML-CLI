import json
import logging

logger = logging.getLogger("tribrain.compressor")

async def compress_output(output: str, task_type: str, task_id: str, agent=None) -> dict:
    """Compress a task output into a structured format before saving to RAG.

    If an API `agent` (anything with an async `.call(prompt)`) is provided it does
    the compression; otherwise — or on any failure — falls back to clean
    Python-based rule extraction.
    """
    prompt = f"""
Analyze the following content and compress it into a structured JSON format.
The content type is: {task_type}
The SQLite reference ID is: {task_id}

You must return ONLY a JSON object with this exact structure:
{{
  "type": "{task_type}",
  "key_patterns": ["list", "of", "key", "keywords", "or", "patterns", "used"],
  "core_structure": "a brief 1-2 sentence description of the solution structure",
  "snippet": "max 10 lines of the most critical code or configuration or decisions snippet",
  "full_ref": "{task_id}"
}}

Content to compress:
\"\"\"
{output}
\"\"\"

Reply JSON only. No markdown.
"""
    
    try:
        if agent is not None:
            response = await agent.call(prompt)
        else:
            response = {"success": False, "output": ""}
        if response.get("success") and response.get("output"):
            # Try parsing the output
            content = response["output"].strip()
            # Clean possible markdown block markers
            if content.startswith("```"):
                lines = content.splitlines()
                if lines[0].startswith("```json") or lines[0].startswith("```"):
                    content = "\n".join(lines[1:-1]) if lines[-1].startswith("```") else "\n".join(lines[1:])
            
            compressed = json.loads(content)
            # Ensure full_ref is set correctly
            compressed["full_ref"] = task_id
            return compressed
    except Exception as e:
        logger.warning(f"LLM compression failed: {e}. Falling back to rule-based compression.")
    
    # Fallback compression if Claude CLI fails or returns invalid JSON
    lines = output.splitlines()
    snippet = "\n".join(lines[:10])
    
    return {
        "type": task_type,
        "key_patterns": [word.strip(",.()\"'") for word in output.split()[:8] if len(word) > 4],
        "core_structure": f"Fallback structured summary of {task_type} task output.",
        "snippet": snippet,
        "full_ref": task_id
    }
