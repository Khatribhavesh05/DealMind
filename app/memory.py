from hindsight_client import Hindsight
from .config import HINDSIGHT_API_URL, HINDSIGHT_API_KEY, HINDSIGHT_BANK_ID

client = Hindsight(
    base_url=HINDSIGHT_API_URL,
    api_key=HINDSIGHT_API_KEY,
)
BANK_ID = HINDSIGHT_BANK_ID


async def ensure_bank():
    try:
        await client.acreate_bank(
            bank_id=BANK_ID,
            name="DealMind Demo",
            mission=(
                "I am a sales memory system that tracks prospect conversations, "
                "price objections, budget constraints, and key stakeholder details "
                "so sales reps can craft highly personalized follow-up emails."
            ),
            disposition={"skepticism": 2, "literalism": 3, "empathy": 4},
        )
        print(f"[Hindsight] Bank '{BANK_ID}' created.")
    except Exception as e:
        msg = str(e).lower()
        if "already exists" in msg or "conflict" in msg or "409" in msg:
            print(f"[Hindsight] Bank '{BANK_ID}' already exists — skipping creation.")
        else:
            raise


async def retain_facts(prospect_id: str, content: str, document_id: str):
    prospect_tag = f"prospect:{prospect_id}"
    await client.aretain(
        bank_id=BANK_ID,
        content=content,
        document_id=document_id,
        context="sales call facts — objections, budget concerns, and stakeholder details extracted from a prospect conversation",
        tags=[prospect_tag],
    )


async def recall_for_prospect(prospect_id: str, query: str, max_tokens: int = 10000):
    prospect_tag = f"prospect:{prospect_id}"
    response = await client.arecall(
        bank_id=BANK_ID,
        query=query,
        tags=[prospect_tag],
        tags_match="any_strict",
        max_tokens=max_tokens,
    )
    return response.results
