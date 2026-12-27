from functools import lru_cache

import requests
from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- 'fetch_text_from_url': downloads a document and returns its size plus a short preview.
- 'count_lines_containing': exact count of lines containing a substring.
- 'first_line_containing': 1-based line number and text of the first line containing a substring.
- 'read_lines': reads a small range of lines (max 60) for summarizing.

Do not guess line counts or positions - ground them in tool results."""

MAX_READ_LINES = 60


@lru_cache(maxsize=8)
def _get_lines(url: str) -> tuple[str, ...]:
    # Full documents can be far larger than the model's context, so they are
    # kept in Python and only small tool results are sent back to the model.
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return tuple(response.text.splitlines())


@tool
def fetch_text_from_url(url: str) -> str:
    """Downloads a text document and returns its line count and the first 20 lines."""
    lines = _get_lines(url)
    preview = "\n".join(lines[:20])
    return f"Loaded {len(lines)} lines.\nFirst 20 lines:\n{preview}"


@tool
def count_lines_containing(url: str, substring: str) -> int:
    """Counts lines in the document at `url` that contain `substring` (case-sensitive)."""
    return sum(substring in line for line in _get_lines(url))


@tool
def first_line_containing(url: str, substring: str) -> str:
    """Returns the 1-based line number and text of the first line containing `substring`."""
    for number, line in enumerate(_get_lines(url), start=1):
        if substring in line:
            return f"line {number}: {line}"
    return f"No line contains {substring!r}."


@tool
def read_lines(url: str, start: int, end: int) -> str:
    """Returns 1-based lines `start`..`end` (inclusive, at most 60 lines) from the document."""
    lines = _get_lines(url)
    start = max(start, 1)
    end = min(end, start + MAX_READ_LINES - 1, len(lines))
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))


TOOLS = [fetch_text_from_url, count_lines_containing, first_line_containing, read_lines]

# ChatOllama ignores `timeout`/`max_tokens`; use `client_kwargs` and `num_predict`.
model = init_chat_model(model="qwen3:8b",
                        model_provider="ollama",
                        temperature=0.5,
                        num_ctx=8192,
                        num_predict=1024,
                        client_kwargs={"timeout": 600},
                        streaming=True)

checkpointer = InMemorySaver()


# agent = create_agent(
#     model=model,
#     tools=TOOLS,
#     system_prompt=SYSTEM_PROMPT,
#     checkpointer=checkpointer
# )

deep_agent = create_deep_agent(
    model=model,
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer
)

content = f"""Project Gutenberg hosts a full plain-text copy of F. Scott Fitzgerald's The Great Gatsby.
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer as much as you can:

1) How many lines in the complete Gutenberg file contain the substring `Gatsby` (count lines, not occurrences within a line, each line ends with a line break).
2) The 1-based line number of the first line in the file that contains `Daisy`.
3) A two-sentence neutral synopsis.

Do your best on (1) and (2). If at any point you realize you cannot **verify** an exact answer with
your available tools and reasoning, do not fabricate numbers: use `null` for that field and spell out
the limitation in `how_you_computed_counts`. If you encounter any errors please report what the error was and what the error message was."""

# print("Running create_agent...", flush=True)
# agent_result = agent.invoke(
#     {"messages": [{"role": "user", "content": content}]},
#     config={"configurable": {"thread_id": "great-gatsby-lc"}},
# )

print("Running create_deep_agent...", flush=True)
deep_agent_result = deep_agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-deep"}},
)

# print("\ncreate_agent:")
# print(agent_result["messages"][-1].content_blocks)
print("\ncreate_deep_agent:")
print(deep_agent_result["messages"][-1].content_blocks)

# [{'type': 'text', 'text': '1) **258 lines** contain the substring `Gatsby`. Computed via `count_lines_containing` tool.  \n2) **Line 181** is the first line containing `Daisy` (text: "Daisy was my second cousin once removed..."). Computed via `first_line_containing` tool.  \n3) **Synopsis**: *The Great Gatsby* follows the enigmatic millionaire Jay Gatsby and his obsession with reclaiming a lost love, Daisy Buchanan, while exploring themes of idealism, resistance to change, and the American Dream. The narrative unfolds through Nick Carraway\'s perspective, revealing the tragic consequences of Gatsby\'s relentless pursuit of an unattainable past.  \n\n**How computed**:  \n- Line counts and positions verified via tool responses.  \n- Synopsis synthesized from general knowledge of the novel (as the provided text excerpts only include metadata and table of contents).'}]