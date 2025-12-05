"""
Multi-framework CDA engine.
Implements rule-based extractors inspired by:
- Fairclough 3D model (textual, discursive practice, social practice)
- Van Dijk ideological square heuristics
- Foucauldian discourse: power/discipline indicators
- Social semiotics: luxury signifiers / color / symbols
- Narrative structure analyzer: simple heuristic for protagonist/antagonist/brand-as-hero

These implementations are heuristic + evidence extraction but are structured .
"""

import re
from typing import Dict, Any, List
from collections import defaultdict
from input_module import sentences
import logging

logger = logging.getLogger(__name__)

def fairclough_3d(text: str) -> Dict[str,str]:
    """
    Return simple textual / discursive / social practice analyses.
    These are short heuristics: extract quotes and label rhetorical devices.
    """
    sents = sentences(text)
    textual = " ".join(sents[:3]) if sents else ""
    # find modal verbs, imperatives, evaluative adjectives as rhetorical flags
    modals = re.findall(r"\b(should|must|need|ought|could|would)\b", text, flags=re.I)
    imperatives = re.findall(r"\b(try|buy|shop|subscribe|donate|act now|save)\b", text, flags=re.I)
    evaluatives = re.findall(r"\b(cheap|expensive|luxury|ethical|sustainable|trash|quality)\b", text, flags=re.I)
    discursive = {
        "rhetorical_devices": {
            "modals": list(set(modals)),
            "imperatives": list(set(imperatives)),
            "evaluatives": list(set(evaluatives))
        },
        "textual_excerpt": textual
    }
    social = {
        "normalization_of_overconsumption": "Frequently frames purchases as routine or necessary." if any(w in text.lower() for w in ["every season","every week","must have","must-have","new drop"]) else "Not prominent",
        "labor_or_ethics_mentions": "present" if "labor" in text.lower() or "worker" in text.lower() else "absent"
    }
    return {"textual_analysis": textual, "discursive_practice": discursive, "social_practice": social}

def van_dijk_ideological_square(text: str) -> Dict[str, Any]:
    """
    Heuristic mapping of in-group vs out-group, positive/negative presentations.
    Scans for 'we/us/our' vs 'they/them' and polar adjectives around subjects.
    """
    res = {"in_group_repr":[], "out_group_repr":[], "positive_self":[], "negative_other":[]}
    # sentences containing we/us/our
    for s in sentences(text):
        low = s.lower()
        if re.search(r"\b(we|our|us|ours)\b", low):
            res["in_group_repr"].append(s.strip())
            if re.search(r"\b(good|best|right|innovative|ethical|sustainable)\b", low):
                res["positive_self"].append(s.strip())
        if re.search(r"\b(they|them|their|those)\b", low):
            res["out_group_repr"].append(s.strip())
            if re.search(r"\b(bad|wrong|cheap|exploit|harm)\b", low):
                res["negative_other"].append(s.strip())
    return res

def foucault_power_detector(text: str) -> Dict[str,Any]:
    """
    Detect indicators of disciplinary power: surveillance, measurement, norm enforcement, beauty norms keywords.
    """
    signals = []
    if re.search(r"\b(camera|surveil|monitor|tracking|analytics|data)\b", text, flags=re.I):
        signals.append("surveillance")
    if re.search(r"\b(diet|thin|fit|beauty|perfect|ideal body)\b", text, flags=re.I):
        signals.append("body_norms")
    if re.search(r"\b(rule|policy|must not|forbidden|allowed)\b", text, flags=re.I):
        signals.append("norm_enforcement")
    return {"power_signals": signals, "notes": "heuristic detection"}

def social_semiotics(text: str) -> Dict[str,Any]:
    """
    Extract symbols, signifiers (luxury words), color references.
    """
    symbols = []
    # common luxury signifiers
    for w in ["limited edition","handmade","couture","bespoke","artisan","heritage","exclusiv"]:
        if w in text.lower():
            symbols.append(w)
    # colors
    colors = re.findall(r"\b(black|white|gold|silver|green|red|blue|pink)\b", text, flags=re.I)
    return {"symbols": symbols, "color_mentions": list(set(colors))}

def narrative_structure(text: str) -> Dict[str,Any]:
    """
    Simple story arc detection:
    - If text uses first-person testimony or biography => protagonist present
    - If text mentions 'solution', 'fix' and brand names => brand-as-hero
    """
    n = {"protagonist_role": None, "antagonist_role": None, "brand_as_hero": False, "narrative_arc": "linear"}
    if re.search(r"\b(I|we|my)\b", text):
        n["protagonist_role"] = "speaker/consumer"
    if re.search(r"\b(problem|crisis|issue|challenge)\b", text):
        n["antagonist_role"] = "systemic / industry"
    if re.search(r"\b(solution|solve|fix|hero|rescue)\b", text):
        n["brand_as_hero"] = True
    return n

# Aggregator
def run_all_frameworks(text: str) -> Dict[str,Any]:
    return {
        "fairclough_3d": fairclough_3d(text),
        "van_dijk": van_dijk_ideological_square(text),
        "foucauldian": foucault_power_detector(text),
        "social_semiotics": social_semiotics(text),
        "narrative": narrative_structure(text)
    }
