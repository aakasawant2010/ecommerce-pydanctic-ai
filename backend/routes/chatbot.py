"""
Chatbot API - Text2NoSQL shopping assistant using Pydantic AI.

How it works:
- Normal conversation (greetings, questions): agent replies with plain text.
- Product queries (show me X, find Y under Z price): agent calls `search_products`
  tool which queries MongoDB and returns matching products.
- The endpoint determines whether to return text or products.
"""

from fastapi import APIRouter, Body
from backend.database import products_collection
from pydantic_ai import Agent, RunContext
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()

router = APIRouter(prefix="/chat", tags=["Chatbot"])


# ----------------------------------------------------
# Dependency class passed to the Agent
# ----------------------------------------------------
class StoreDeps(BaseModel):
    """Stores products found during a tool call."""

    found_products: List[Dict[str, Any]] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


# ----------------------------------------------------
# AI Agent
# ----------------------------------------------------
agent = Agent(
    "groq:qwen/qwen3-32b",
    deps_type=StoreDeps,
    system_prompt=(
        "You are a friendly shopping assistant for ClothStore — an online clothing store. "
        "The store has 3 categories: men, women, and kids.\n\n"

        "RULES:\n"

        "1. If the user greets you or asks who you are, reply naturally.\n"

        "2. If the user wants to search, browse or buy products, ALWAYS call the "
        "`search_products` tool. Never invent products.\n"

        "3. After the tool call, summarize what was searched.\n"

        "4. If the query is unrelated to shopping or clothes, reply:\n"
        "'Sorry, I can't help with that. "
        "For assistance contact customer care at 546464434.'\n"

        "5. Never fabricate product names, prices or descriptions."
    ),
)


# ----------------------------------------------------
# Tool: Search Products
# ----------------------------------------------------
@agent.tool
def search_products(
    ctx: RunContext[StoreDeps],
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    max_price: Optional[int] = None,
    min_price: Optional[int] = None,
) -> str:
    """
    Search products from MongoDB.
    """

    query: Dict[str, Any] = {}

    if category:
        query["category"] = {
            "$regex": f"^{category.strip()}$",
            "$options": "i",
        }

    if keyword:
        query["name"] = {
            "$regex": keyword.strip(),
            "$options": "i",
        }

    price_filter = {}

    if min_price is not None:
        price_filter["$gte"] = min_price

    if max_price is not None:
        price_filter["$lte"] = max_price

    if price_filter:
        query["price"] = price_filter

    products = list(products_collection.find(query).limit(8))

    processed_products = []

    for product in products:
        product["id"] = str(product["_id"])
        product.pop("_id", None)
        product.pop("image_data", None)
        product.pop("image_content_type", None)
        processed_products.append(product)

    ctx.deps.found_products = processed_products

    if not processed_products:
        return "No products found matching your search."

    return f"Found {len(processed_products)} matching products."


# ----------------------------------------------------
# Chat Endpoint
# ----------------------------------------------------
@router.post("")
async def chat_bot(data: dict = Body(...)):
    """
    Chat endpoint.
    """

    user_message = data.get("message", "").strip()

    if not user_message:
        return {
            "type": "text",
            "message": "Please type a message.",
            "data": None,
        }

    deps = StoreDeps()

    try:

        result = await agent.run(
            user_message,
            deps=deps,
        )

        # Compatible with pydantic-ai 0.0.24
        text_reply = result.data

        if deps.found_products:
            return {
                "type": "products",
                "message": text_reply,
                "data": deps.found_products,
            }

        return {
            "type": "text",
            "message": text_reply,
            "data": None,
        }

    except Exception as e:
        print(f"[Chatbot Error] {type(e).__name__}: {e}")

        return {
            "type": "text",
            "message": (
                "Sorry, I ran into an issue. "
                "Please try again later or contact customer care."
            ),
            "data": None,
        }