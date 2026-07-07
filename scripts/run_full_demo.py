"""
DealMind Full Demo — run_full_demo.py

Processes all 5 calls for Sarah Chen / MidWest Manufacturing sequentially:
  - Each call: extract structured facts (cheap model) → retain in Hindsight
  - From call 3 onward: reflect() to surface synthesized beliefs, not just raw facts
  - After all 5 calls: final recall + personalized email generation (strong model)

Reflect is separate from recall: recall returns raw remembered facts,
reflect runs an agentic reasoning loop over the accumulated memory and
synthesizes a belief (e.g. "this deal is high-intent, price-sensitive,
CFO-gated") — which is what DealMind uses for deal risk scoring later.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.memory import client as hindsight_client, ensure_bank, BANK_ID
from app.cascade import extraction_agent, generation_agent

PROSPECT_ID = "sarah-chen-midwest"
PROSPECT_TAG = f"prospect:{PROSPECT_ID}"
TRANSCRIPTS_DIR = Path(__file__).resolve().parent.parent / "data" / "transcripts"

CALLS = [
    ("call-sarah-chen-20240612", "sarah-chen-call-1.txt"),
    ("call-sarah-chen-20240617", "sarah-chen-call-2.txt"),
    ("call-sarah-chen-20240628", "sarah-chen-call-3.txt"),
    ("call-sarah-chen-20240711", "sarah-chen-call-4.txt"),
    ("call-sarah-chen-20240722", "sarah-chen-call-5.txt"),
]

# Reflect query: asks for synthesized deal belief, not just fact retrieval.
# "mid" budget runs multiple search iterations to surface observations and
# synthesize across facts — more likely to produce a genuine belief statement.
REFLECT_QUERY = (
    "Based on everything known about this prospect, what is the current deal status "
    "and the main blocker? Form a synthesized belief: is this deal progressing well, "
    "stalling, or showing risk signals? What should the sales rep focus on next?"
)

# Grounding constraint — prevents the strong model from hallucinating figures
# not present in the recalled memories (core to DealMind's positioning).
EMAIL_PROMPT_TEMPLATE = """
You are Jordan Ellis, Account Executive at TechFlow Inc., writing a follow-up email after a series of sales calls.

GROUNDING CONSTRAINT:
You must only reference facts, figures, names, dates, and details that are explicitly present in the recalled memory provided below. Do not invent, estimate, assume, or fabricate any numbers, costs, savings figures, hourly rates, or other specifics that are not directly stated in the memory. If the memory does not contain a specific figure, refer to the benefit qualitatively instead of inventing a number. Every dollar amount, date, and name you use must be traceable to a specific line in the recalled memory.

Recalled memories about this prospect:
{memories}

Write a follow-up email after the fifth and final call, which ended with the prospect ready to sign:
- Subject line
- Reference the full arc of the deal — the journey from price concern through CFO approval to legal sign-off
- Confirm the next concrete step (sending the final contract)
- Sign off as Jordan Ellis, Account Executive, TechFlow Inc.
"""


def _sep(title: str, width: int = 72):
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print('═' * width)


def _model_meta(label: str, model: str, cost: float, saved: float, latency_ms: float):
    pct = saved / (cost + saved) * 100 if (cost + saved) > 0 else 0
    print(f"\n  ┌─ {label}")
    print(f"  │  Model   : {model}")
    print(f"  │  Cost    : ${cost:.6f}  |  Saved: ${saved:.6f} ({pct:.1f}%)")
    print(f"  │  Latency : {latency_ms:.0f} ms")
    print(f"  └─")


def _build_extraction_prompt(transcript: str) -> str:
    return f"""
You are a CRM data extraction assistant. Read the sales call transcript below and extract the key facts into valid JSON.

Return ONLY a JSON object with these exact keys:
- prospect_name (string)
- prospect_title (string)
- company (string)
- call_date (string — as written in the transcript header)
- participants (array of strings — names and titles of everyone on the call)
- objection (string — main objection or concern raised, or "none" if none)
- budget_concern (string — any budget numbers or approval thresholds mentioned, or "none")
- stakeholders (array of objects with "name", "role", "notes" — include any new stakeholders mentioned)
- new_developments (string — what changed or progressed since the previous call)
- next_step (string — agreed next action)
- deal_signals (string — "positive", "neutral", or "negative" — based on tone and outcome of the call)

Transcript:
{transcript}

Return only the JSON, no markdown fences, no extra text.
""".strip()


async def process_call(call_num: int, doc_id: str, filename: str) -> dict:
    """Extract facts from one transcript, retain, and (from call 3) reflect."""
    transcript_path = TRANSCRIPTS_DIR / filename
    transcript = transcript_path.read_text()

    _sep(f"CALL {call_num}/5 — {filename}")

    # ── Extract facts ─────────────────────────────────────────────────────────
    print(f"\n  Extracting facts with cheap model...")
    prompt = _build_extraction_prompt(transcript)
    t0 = time.perf_counter()
    result = await extraction_agent.run(prompt, max_tokens=1500, temperature=0.1)
    latency = (time.perf_counter() - t0) * 1000

    raw = result.content.strip()
    try:
        facts = json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        facts = json.loads(cleaned)

    _model_meta("Extraction", result.model_used, result.total_cost, result.cost_saved, latency)
    print(f"\n  Facts extracted:\n{json.dumps(facts, indent=4)}")

    # ── Retain ────────────────────────────────────────────────────────────────
    content_to_retain = (
        f"Sales call {call_num} with {facts.get('prospect_name')} "
        f"({facts.get('prospect_title')}) at {facts.get('company')} on {facts.get('call_date')}.\n"
        f"Participants: {', '.join(facts.get('participants', []))}\n"
        f"Objection: {facts.get('objection')}\n"
        f"Budget concern: {facts.get('budget_concern')}\n"
        f"Stakeholders: {json.dumps(facts.get('stakeholders', []))}\n"
        f"New developments: {facts.get('new_developments')}\n"
        f"Agreed next step: {facts.get('next_step')}\n"
        f"Deal signal: {facts.get('deal_signals')}"
    )
    await hindsight_client.aretain(
        bank_id=BANK_ID,
        content=content_to_retain,
        document_id=doc_id,
        context="sequential sales call — tracking deal progression, objections, stakeholder changes, and deal health signals",
        tags=[PROSPECT_TAG],
    )
    print(f"\n  ✓ Retained as document_id='{doc_id}'")

    # ── Reflect (from call 3 onward) ──────────────────────────────────────────
    if call_num >= 3:
        print(f"\n  Running reflect() to synthesize deal belief after {call_num} calls...")
        t0 = time.perf_counter()
        reflect_response = await hindsight_client.areflect(
            bank_id=BANK_ID,
            query=REFLECT_QUERY,
            tags=[PROSPECT_TAG],
            tags_match="any_strict",
            budget="mid",
        )
        reflect_latency = (time.perf_counter() - t0) * 1000

        print(f"\n  ┌─ Reflect — synthesized deal belief (after call {call_num})")
        print(f"  │  Latency : {reflect_latency:.0f} ms")
        print(f"  └─")
        print(f"\n  {'─' * 60}")
        print(f"  SYNTHESIZED BELIEF:\n")
        print(f"  {reflect_response.text}")
        if reflect_response.based_on:
            print(f"\n  Based on {len(reflect_response.based_on)} source fact(s):")
            for i, fact in enumerate(reflect_response.based_on[:5], 1):
                fact_text = fact.text if hasattr(fact, 'text') else str(fact)
                print(f"    [{i}] {fact_text[:120]}{'...' if len(fact_text) > 120 else ''}")
        print(f"  {'─' * 60}")

    return facts


async def main():
    print("\n🧠 DealMind Full Demo — Sarah Chen / MidWest Manufacturing (5 calls)\n")

    # ── 0. Bank ───────────────────────────────────────────────────────────────
    _sep("STEP 0 — Initialise Hindsight bank")
    await ensure_bank()

    # ── 1–5. Process each call sequentially ───────────────────────────────────
    all_facts = []
    for call_num, (doc_id, filename) in enumerate(CALLS, start=1):
        facts = await process_call(call_num, doc_id, filename)
        all_facts.append(facts)

    # ── 6. Final recall + email ───────────────────────────────────────────────
    _sep("FINAL STEP — Recall accumulated memory + generate email")

    recall_query = (
        "deal progression, price negotiation, CFO approval, stakeholder changes, "
        "contract status, and agreed next steps for Sarah Chen at MidWest Manufacturing Co."
    )
    print(f"\n  Recalling memories for '{PROSPECT_TAG}'...")
    t0 = time.perf_counter()
    recall_response = await hindsight_client.arecall(
        bank_id=BANK_ID,
        query=recall_query,
        tags=[PROSPECT_TAG],
        tags_match="any_strict",
        max_tokens=10000,
    )
    recall_latency = (time.perf_counter() - t0) * 1000
    memories = recall_response.results

    print(f"  ⏱  Recall latency: {recall_latency:.0f} ms")
    print(f"  Recalled {len(memories)} memory result(s):\n")
    for i, m in enumerate(memories, 1):
        print(f"  [{i}] {m.text}")

    if memories:
        recalled_text = "\n\n".join(m.text for m in memories)
    else:
        recalled_text = "\n".join(f.get('new_developments', '') for f in all_facts)
        print("\n  (No Hindsight memories yet — using extracted facts as fallback)")

    print(f"\n  Generating final follow-up email with strong model...")
    email_prompt = EMAIL_PROMPT_TEMPLATE.format(memories=recalled_text)
    t0 = time.perf_counter()
    email_result = await generation_agent.run(
        email_prompt, max_tokens=1000, temperature=0.7, complexity_hint="expert"
    )
    email_latency = (time.perf_counter() - t0) * 1000

    _model_meta("Email generation", email_result.model_used, email_result.total_cost,
                email_result.cost_saved, email_latency)
    print(f"\n  Final email:\n")
    print(email_result.content)

    # ── Summary ───────────────────────────────────────────────────────────────
    _sep("RUN COMPLETE")
    print(f"""
  5 calls processed for prospect: {PROSPECT_ID}
  Memories retained   : {len(CALLS)} documents
  Memories recalled   : {len(memories)}
  Reflect runs        : {len(CALLS) - 2} (calls 3, 4, 5)
  Email model         : {email_result.model_used}
  Total email cost    : ${email_result.total_cost:.6f}
""")


async def _run():
    try:
        await main()
    finally:
        await hindsight_client.aclose()


if __name__ == "__main__":
    asyncio.run(_run())
