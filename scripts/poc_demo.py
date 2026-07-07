"""
DealMind POC — retain → recall → generate

Proves the core loop end-to-end:
  1. Extract structured facts from a sales call transcript (cheap Groq model)
  2. Store facts in Hindsight memory (retain)
  3. Pull back memories for this prospect (recall)
  4. Draft a personalized follow-up email (strong Groq model)
"""

import asyncio
import json
import sys
import time
from pathlib import Path

# Make sure the project root is on the path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.memory import ensure_bank, retain_facts, recall_for_prospect
from app.cascade import extraction_agent, generation_agent

# ─── Hardcoded prospect + transcript ─────────────────────────────────────────

PROSPECT_ID = "sarah-chen-midwest"
CALL_DOCUMENT_ID = "call-sarah-chen-20240612"

SAMPLE_TRANSCRIPT = """
Sales Call — June 12, 2024
Participants: Jordan Ellis (Account Executive, TechFlow Inc.) | Sarah Chen (Director of Operations, MidWest Manufacturing Co.)

Jordan: Sarah, thanks for making the time today. Last week you mentioned your team is drowning in manual reporting — I wanted to show you exactly how TechFlow automates that.

Sarah: Right, yes. Our production reports take two analysts almost a full day every Monday. It's brutal, and by the time leadership has the numbers they're already a day old.

Jordan: That's exactly the pain we fix. TechFlow pulls directly from your ERP and IoT sensors, generates the reports automatically, and has them in leadership's inbox by 6 AM. No analysts touching it.

Sarah: I can see the value. Walk me through what integration with our inventory system looks like — we run SAP Business One.

Jordan: SAP B1 is one of our standard connectors. Setup is about two days. After that, any data in SAP can feed your dashboards or trigger automated alerts.

Sarah: Okay. So what does this cost?

Jordan: For your team size and the feature set we've discussed, we'd be looking at $2,400 per month on an annual contract.

Sarah: That's... higher than I expected. Honestly, Jordan, my approved budget for tools in this category is $1,800 a month. Anything above $2,000 I have to take to our CFO for sign-off. That's Michael Torres — he controls all technology spend above that threshold.

Jordan: I understand. Is Michael involved in the day-to-day operational pain you're describing, or is this more of a numbers conversation for him?

Sarah: It's mostly numbers for Michael. He'll want to see ROI — what we get versus what we already pay. We're currently on Zapier for some of this, which costs us $800 a month, but it keeps breaking on the SAP connection and we spend time fixing it.

Jordan: So there's an $800 offset already. And the analyst time saved — do you have a rough hourly rate for those two analysts?

Sarah: Fully loaded, they're around $65 an hour each. So eight hours every Monday, two of them — that's over $4,000 a month in labor we could recapture.

Jordan: Exactly. So the net ROI case for Michael is: replace $800 in Zapier costs plus $4,000 in analyst time, for a net of $4,800 monthly savings against a $2,400 investment. That's 100% ROI in month one.

Sarah: When you put it that way, it sounds compelling. But I still can't sign this without Michael's approval. I'm not going to commit to something and have it blow up on me internally.

Jordan: Completely fair, and I respect that. What if we set up a 30-minute call — you, me, and Michael — early next week? I'll send over a one-page ROI summary before we meet so Michael can see the numbers before we're in the room.

Sarah: That could work. Michael is usually free Tuesday mornings. Let me check with him and get back to you by end of day Friday.

Jordan: Perfect. I'll send the ROI summary today so you have it ahead of Friday. And Sarah — if Michael comes back with a budget ceiling of $2,000, is there flexibility on our end to find a number that works?

Sarah: I think if you can get close to $2,000, Michael would probably approve it. But I'd need him in the room before I can promise anything.

Jordan: Understood. I'll be in touch with that ROI doc. Thanks again, Sarah.
"""

# ─── Prompts ─────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = f"""
You are a CRM data extraction assistant. Read the sales call transcript below and extract the key facts into valid JSON.

Return ONLY a JSON object with these exact keys:
- prospect_name (string)
- prospect_title (string)
- company (string)
- objection (string — one sentence describing the main sales objection)
- budget_concern (string — specific budget numbers and approval thresholds mentioned)
- stakeholders (array of objects with "name", "role", "notes")
- current_tool (string — existing tool or solution being replaced)
- key_interests (array of strings — features or outcomes the prospect cares about)
- next_step (string — agreed next action)

Transcript:
{SAMPLE_TRANSCRIPT}

Return only the JSON, no markdown fences, no extra text.
"""

# Grounding constraint: DealMind's core value proposition is "memory-grounded, not generic AI" —
# emails that cite invented figures (made-up ROI %, fabricated hourly rates, assumed savings)
# destroy that positioning and create legal/trust risk if sent to a real prospect. Every fact
# in the output must be traceable to a line in the recalled memory, nothing more.
EMAIL_PROMPT_TEMPLATE = """
You are Jordan Ellis, Account Executive at TechFlow Inc., writing a follow-up email after a discovery call.

GROUNDING CONSTRAINT — read this before writing anything:
You must only reference facts, figures, names, dates, and details that are explicitly present in the recalled memory provided below. Do not invent, estimate, assume, or fabricate any numbers, costs, savings figures, hourly rates, or other specifics that are not directly stated in the memory. If the memory does not contain a specific figure (e.g. exact ROI percentage, cost savings amount, competitor pricing), refer to the benefit qualitatively (e.g. "meaningful cost savings") instead of inventing a number. Every dollar amount, date, and name you use must be traceable to a specific line in the recalled memory.

Recalled memories about this prospect:
{memories}

Write a follow-up email with:
- Subject line
- Warm opening that references something specific from the call
- An ROI summary built only from figures present in the recalled memory above
- A clear call-to-action for the three-way meeting with the CFO
- Sign off as Jordan Ellis, Account Executive, TechFlow Inc.

Do not use any placeholder text like [Name] or [Your Name] — use the actual names from the memories.
"""

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _print_separator(title: str):
    width = 70
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def _print_step_meta(label: str, model: str, cost: float, saved: float, latency_ms: float):
    print(f"\n  ┌─ {label}")
    print(f"  │  Model used : {model}")
    print(f"  │  Cost       : ${cost:.6f}")
    print(f"  │  Cost saved : ${saved:.6f} ({saved / (cost + saved) * 100:.1f}% vs always using strong model)" if (cost + saved) > 0 else f"  │  Cost saved : $0.000000")
    print(f"  │  Latency    : {latency_ms:.0f} ms")
    print(f"  └─")


# ─── Main loop ───────────────────────────────────────────────────────────────

async def main():
    print("\n🧠 DealMind POC — retain → recall → generate\n")

    # ── 0. Ensure Hindsight bank exists ──────────────────────────────────────
    _print_separator("STEP 0 — Initialise Hindsight bank")
    await ensure_bank()

    # ── 1. Extract facts (cheap model) ───────────────────────────────────────
    _print_separator("STEP 1 — Extract structured facts from transcript (cheap model)")
    print("\n  Running extraction on transcript...")
    t0 = time.perf_counter()
    extraction_result = await extraction_agent.run(EXTRACTION_PROMPT, max_tokens=1500, temperature=0.1)
    extraction_latency = (time.perf_counter() - t0) * 1000

    raw_json = extraction_result.content.strip()
    try:
        facts = json.loads(raw_json)
    except json.JSONDecodeError:
        # Sometimes models wrap in backticks even when asked not to — strip fences
        import re
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.MULTILINE).strip()
        facts = json.loads(cleaned)

    _print_step_meta(
        "Extraction",
        extraction_result.model_used,
        extraction_result.total_cost,
        extraction_result.cost_saved,
        extraction_latency,
    )
    print("\n  Extracted facts:")
    print(json.dumps(facts, indent=4))

    # ── 2. Retain facts in Hindsight ─────────────────────────────────────────
    _print_separator("STEP 2 — Store facts in Hindsight (retain)")
    facts_as_text = (
        f"Sales call with {facts.get('prospect_name')} ({facts.get('prospect_title')}) at {facts.get('company')}.\n"
        f"Objection: {facts.get('objection')}\n"
        f"Budget concern: {facts.get('budget_concern')}\n"
        f"Key stakeholders: {json.dumps(facts.get('stakeholders', []))}\n"
        f"Current tool being replaced: {facts.get('current_tool')}\n"
        f"Key interests: {', '.join(facts.get('key_interests', []))}\n"
        f"Agreed next step: {facts.get('next_step')}"
    )
    await retain_facts(PROSPECT_ID, facts_as_text, CALL_DOCUMENT_ID)
    print(f"\n  ✓ Retained under document_id='{CALL_DOCUMENT_ID}', tag='prospect:{PROSPECT_ID}'")
    print(f"\n  Content stored:\n  {facts_as_text}")

    # ── 3. Recall memories for this prospect ─────────────────────────────────
    _print_separator("STEP 3 — Recall memories from Hindsight (recall)")
    recall_query = (
        f"price objection, budget constraints, CFO approval, stakeholders, and "
        f"key interests for {facts.get('prospect_name')} at {facts.get('company')}"
    )
    print(f"\n  Query: \"{recall_query}\"")
    t0 = time.perf_counter()
    memories = await recall_for_prospect(PROSPECT_ID, recall_query)
    recall_latency = (time.perf_counter() - t0) * 1000

    print(f"\n  ⏱  Recall latency: {recall_latency:.0f} ms")
    if not memories:
        print("\n  ⚠  No memories returned yet. Hindsight may need a moment to process.")
        print("     This is normal on first run — the retain call triggers async fact extraction.")
        print("     Try running the script again in ~30 seconds.")
        recalled_text = facts_as_text  # fall back to raw facts for the demo
    else:
        recalled_text = "\n\n".join(m.text for m in memories)
        print(f"\n  Recalled {len(memories)} memory result(s):\n")
        for i, m in enumerate(memories, 1):
            print(f"  [{i}] {m.text}\n")

    # ── 4. Generate personalised follow-up email (strong model) ──────────────
    _print_separator("STEP 4 — Draft personalised follow-up email (strong model)")
    email_prompt = EMAIL_PROMPT_TEMPLATE.format(memories=recalled_text)
    print("\n  Generating email...")
    t0 = time.perf_counter()
    email_result = await generation_agent.run(
        email_prompt, max_tokens=1000, temperature=0.7, complexity_hint="expert"
    )
    email_latency = (time.perf_counter() - t0) * 1000

    _print_step_meta(
        "Generation",
        email_result.model_used,
        email_result.total_cost,
        email_result.cost_saved,
        email_latency,
    )
    print("\n  Follow-up email draft:\n")
    print(email_result.content)

    # ── 5. Summary ────────────────────────────────────────────────────────────
    _print_separator("SUMMARY")
    total_cost = extraction_result.total_cost + email_result.total_cost
    total_saved = extraction_result.cost_saved + email_result.cost_saved
    print(f"""
  Pipeline complete ✓

  Step 1 — Extraction
    Model  : {extraction_result.model_used}
    Cost   : ${extraction_result.total_cost:.6f}
    Saved  : ${extraction_result.cost_saved:.6f}
    Latency: {extraction_latency:.0f} ms

  Step 3 — Recall (Hindsight)
    Results: {len(memories)} memories
    Latency: {recall_latency:.0f} ms

  Step 4 — Generation
    Model  : {email_result.model_used}
    Cost   : ${email_result.total_cost:.6f}
    Saved  : ${email_result.cost_saved:.6f}
    Latency: {email_latency:.0f} ms

  ─────────────────────────────
  Total LLM cost : ${total_cost:.6f}
  Total saved    : ${total_saved:.6f}
""")


async def _run():
    from app.memory import client as hindsight_client
    try:
        await main()
    finally:
        await hindsight_client.aclose()


if __name__ == "__main__":
    asyncio.run(_run())
