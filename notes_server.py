import json
from pathlib import Path
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("workspace-notes")
STORE_FILE = Path(__file__).parent / "notes_store.json"


def _load_notes() -> dict:
    if not STORE_FILE.exists():
        return {}
    return json.loads(STORE_FILE.read_text(encoding="utf-8"))


def _save_notes(notes: dict) -> None:
    STORE_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")


@mcp.tool()
def add_note(title: str, content: str) -> str:
    """Save or update a workspace note by title."""
    notes = _load_notes()
    notes[title.strip().lower()] = {"title": title.strip(), "content": content.strip()}
    _save_notes(notes)
    return json.dumps({"ok": True, "saved": title.strip()})


# TODO 1A: Write @mcp.tool() `get_note(title: str) -> str`
# - Load notes via `_load_notes()`, look up `title.strip().lower()`.
# - If missing, return `json.dumps({"ok": False, "error": f"Note '{title}' not found."})`.
# - If found, return `json.dumps({"ok": True, "note": item})`.
@mcp.tool()
def get_note(title: str) -> str:
    """Retrieve a workspace note by title."""
    notes = _load_notes()
    key = title.strip().lower()
    if key not in notes:
        return json.dumps({"ok": False, "error": f"Note '{title}' not found."})
    return json.dumps({"ok": True, "note": notes[key]})


# TODO 1B: Write @mcp.tool() `list_notes() -> str`
# - Load notes via `_load_notes()` and return `json.dumps({"ok": True, "titles": [v["title"] for v in notes.values()]})`.
@mcp.tool()
def list_notes() -> str:
    """List all workspace note titles."""
    notes = _load_notes()
    titles = [v["title"] for v in notes.values()]
    return json.dumps({"ok": True, "titles": titles})


if __name__ == "__main__":
    mcp.run(transport="stdio")