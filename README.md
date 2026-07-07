# DealMind

AI sales follow-up agent with persistent memory.

**Stack:** FastAPI · Hindsight Cloud (memory) · Groq via CascadeFlow (LLM routing)

---

## Setup

### 1. Create a virtual environment

```bash
cd dealmind
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Then fill in your keys in .env
```

Required keys:

| Variable | Where to get it |
|---|---|
| `HINDSIGHT_API_KEY` | https://ui.hindsight.vectorize.io |
| `HINDSIGHT_BANK_NAME` | Choose any name (e.g. `dealmind-demo`) |
| `GROQ_API_KEY` | https://console.groq.com |

---

## Run the POC demo

This script validates the full retain → recall → generate loop:

```bash
python scripts/poc_demo.py
```

**What it does:**

1. **Extracts** structured facts from a hardcoded sales call transcript (price objection, budget threshold, CFO stakeholder) using the cheap Groq model (`llama-3.1-8b-instant`)
2. **Stores** those facts in Hindsight memory (`retain`)
3. **Recalls** relevant memories for this prospect from Hindsight
4. **Generates** a personalised follow-up email using the strong Groq model (`llama-3.3-70b-versatile`)
5. **Prints** extracted facts · recalled memory · final email · model used · cost · latency at each step

> **First run note:** On first run, Hindsight triggers async fact extraction after `retain`. If the recall step returns 0 memories, wait ~30 seconds and run again — they'll be there.

---

## Run the API server

```bash
uvicorn app.main:app --reload
```

Server starts at `http://localhost:8000`. The `/health` endpoint confirms it's running.

---

## CascadeFlow model routing

Two Groq models are configured:

| Role | Model | Use case |
|---|---|---|
| Drafter (cheap) | `llama-3.1-8b-instant` | Structured extraction — JSON facts from transcripts |
| Verifier (strong) | `llama-3.3-70b-versatile` | Email generation — creative, personalised output |

CascadeFlow tries the cheap model first and only escalates to the strong model when output quality falls below the configured threshold. The demo script uses `quality_threshold=0.5` for extraction (cheap model wins) and `quality_threshold=0.92` for generation (forces escalation).

---

## Project structure

```
dealmind/
├── app/
│   ├── config.py       # Env vars + model names
│   ├── memory.py       # Hindsight client wrapper (retain / recall)
│   ├── cascade.py      # CascadeFlow agent setup (extraction + generation)
│   └── main.py         # FastAPI app skeleton
├── scripts/
│   └── poc_demo.py     # End-to-end POC script
├── .env                # Your secrets (gitignored)
├── .env.example        # Template
├── requirements.txt
└── README.md
```
