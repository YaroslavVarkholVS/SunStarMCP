from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv

from parsers.pdf_parser import parse_recipe_pdf
from store.qdrant_store import upsert_chunks, search_chunks

load_dotenv()  # loads OPENAI_API_KEY (and QDRANT_HOST/PORT if set) from .env

mcp = FastMCP("recipe-store")


@mcp.tool()
def ping(message: str) -> str:
    """Echo a message back — sanity check tool."""
    return f"pong: {message}"


@mcp.tool()
def ingest_pdf(path: str, collection: str = "recipes") -> dict:
    """
    Parse a recipe/cookbook PDF, embed each chunk, and upsert it into
    the Qdrant vector store.

    Extracts one chunk per qualifying page (recipe or narrative content;
    pages with no useful text -- pure photos, dividers -- are skipped).
    Recipe chunks include a best-effort title. Re-running this on the
    same PDF updates existing points rather than duplicating them.
    """
    chunks = parse_recipe_pdf(path)
    chunk_dicts = [c.to_dict() for c in chunks]

    upserted_count = upsert_chunks(chunk_dicts, collection_name=collection)

    recipe_count = sum(1 for c in chunk_dicts if c["type"] == "recipe")
    narrative_count = sum(1 for c in chunk_dicts if c["type"] == "narrative")

    return {
        "status": "ingested",
        "path": path,
        "collection": collection,
        "chunks_ingested": upserted_count,
        "recipe_chunks": recipe_count,
        "narrative_chunks": narrative_count,
    }


@mcp.tool()
def search_recipes(query: str, limit: int = 5, collection: str = "recipes") -> list[dict]:
    """Search stored recipes and history content by semantic similarity to the query."""
    return search_chunks(query, collection_name=collection, limit=limit)


if __name__ == "__main__":
    mcp.run()

