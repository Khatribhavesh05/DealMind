from cascadeflow import CascadeAgent, ModelConfig
from cascadeflow.quality.quality import QualityConfig
from .config import GROQ_CHEAP_MODEL, GROQ_STRONG_MODEL

# Cost is per-1K tokens (USD). Groq public pricing as of mid-2025:
#   llama-3.1-8b-instant  ~$0.065/1M tokens avg → 0.000065/1K
#   llama-3.3-70b-versatile ~$0.69/1M tokens avg → 0.00069/1K
_cheap = ModelConfig(
    name=GROQ_CHEAP_MODEL,
    provider="groq",
    cost=0.000065,
)
_strong = ModelConfig(
    name=GROQ_STRONG_MODEL,
    provider="groq",
    cost=0.00069,
)

# quality={"threshold": 0.4} → cheap model wins most structured-extraction tasks
extraction_agent = CascadeAgent(
    models=[_cheap, _strong],
    quality={"threshold": 0.4},
)

# QualityConfig.strict() → high thresholds force escalation for creative generation
generation_agent = CascadeAgent(
    models=[_cheap, _strong],
    quality_config=QualityConfig.strict(),
)
