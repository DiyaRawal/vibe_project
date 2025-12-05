"""
Psychological Scoring Engine:
Produces normalized 0.0-1.0 scores for:
- materialism
- social comparison
- identity construction
- impulse/urgency
- moral disengagement
- emotion intensity

Strategy:
- Lexicon counts (configurable)
- Zero-shot prediction hook (optional)
- Weighted combination with normalization
 lexicon heuristics can be replaced with learned classifiers or zero-shot pipelines later.
"""

import re
from typing import Dict, Any
from collections import Counter
from input_module import sentences, simple_tokens
import logging

logger = logging.getLogger(__name__)

# Lexicons (expand as required)
MATERIALISM_LEX = ["brand","luxury","expensive","designer","status","wealth","rich","aspire","premium"]
IMPULSE_LEX = ["buy now","limited time","hurry","instant","today","deal","flash","sale","order now","shop now"]
COMPARISON_LEX = ["compare","compare to","like them","be like","keep up","trend","popular","peer"]
MORAL_DISENGAGE_LEX = ["it's fine","no big deal","everyone does it","justifiable","worth it","not our problem"]
EMOTION_LEX = ["angry","sad","guilt","guilty","shame","happy","pride","anxious","anxiety","fear","joy"]

def _count_phrases(text: str, lex):
    t = text.lower()
    c = 0
    for item in lex:
        c += t.count(item)
    return c

def _normalize_count(count: int, n_words: int, scale=200.0):
    # heuristic normalization: occurrences per `scale` words
    return min(1.0, (count / max(1, n_words)) * scale)

def compute_scores(text: str) -> Dict[str, float]:
    t = text or ""
    n_words = max(1, len(simple_tokens(t)))
    mcount = _count_phrases(t, MATERIALISM_LEX)
    icount = _count_phrases(t, IMPULSE_LEX)
    ccount = _count_phrases(t, COMPARISON_LEX)
    mdis = _count_phrases(t, MORAL_DISENGAGE_LEX)
    emot_count = _count_phrases(t, EMOTION_LEX)

    # normalize heuristics (can tune denominators)
    materialism = round(min(1.0, (mcount / max(1, n_words/100.0))), 3)
    impulse = round(min(1.0, (icount / max(1, n_words/150.0))), 3)
    comparison = round(min(1.0, (ccount / max(1, n_words/150.0))), 3)
    moral_diseng = round(min(1.0, (mdis / max(1, n_words/200.0))), 3)
    emotion_intensity = round(min(1.0, (emot_count / max(1, n_words/100.0))), 3)

    # identity construction score: approximate by materialism + social comparison
    identity = round(min(1.0, 0.6*materialism + 0.4*comparison), 3)

    return {
        "materialism": materialism,
        "impulse": impulse,
        "social_comparison": comparison,
        "identity_construction": identity,
        "moral_disengagement": moral_diseng,
        "emotion_intensity": emotion_intensity
    }
