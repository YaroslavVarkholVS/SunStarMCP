from mcp.server.fastmcp import FastMCP
from parsers.pdf_parser import parse_recipe_pdf

mcp = FastMCP("recipe-store")


@mcp.tool()
def ping(message: str) -> str:
    """Echo a message back — sanity check tool."""
    return f"pong: {message}"


@mcp.tool()
def search_recipes(query: str, limit: int = 5) -> list[dict]:
    """Search stored recipes by semantic similarity to the query."""
    return [
        {"title": "Fake Pancakes", "score": 0.91, "snippet": "Mix flour, eggs, milk..."},
        {"title": "Fake Omelette", "score": 0.85, "snippet": "Whisk eggs, add cheese..."},
    ][:limit]

# Temporary in-memory store until Qdrant embedding/upsert is wired in.
# Keyed by source name -> list of chunk dicts. Replace this with real
# Qdrant collection writes in the next step.
_ingested_chunks: dict[str, list[dict]] = {}

@mcp.tool()
def ingest_pdf(path: str, collection: str = "recipes") -> dict:
    """
    Parse a recipe/cookbook PDF and prepare its contents for storage.

    Extracts one chunk per qualifying page (recipe or narrative content;
    pages with no useful text -- pure photos, dividers -- are skipped).
    Recipe chunks include a best-effort title. Currently stores parsed
    chunks in memory (real Qdrant embedding + upsert lands in the next
    step) so you can inspect ingestion results end-to-end via the
    Inspector before wiring in the vector DB.
    """
    chunks = parse_recipe_pdf(path)
    chunk_dicts = [c.to_dict() for c in chunks]

    _ingested_chunks.setdefault(collection, [])
    _ingested_chunks[collection].extend(chunk_dicts)

    recipe_count = sum(1 for c in chunk_dicts if c["type"] == "recipe")
    narrative_count = sum(1 for c in chunk_dicts if c["type"] == "narrative")

    return {
        "status": "parsed",  # will become "ingested" once Qdrant upsert is wired in
        "path": path,
        "collection": collection,
        "chunks_parsed": len(chunk_dicts),
        "recipe_chunks": recipe_count,
        "narrative_chunks": narrative_count,
    }


if __name__ == "__main__":
    mcp.run()
