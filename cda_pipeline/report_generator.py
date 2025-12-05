
"""
Report generation: combine analysis JSON + markdown generator + save files.
Produces:
- structured JSON file
- markdown report file (human readable)
- optionally returns visualization paths

This module depends on outputs from frameworks + scoring + preprocessing.
"""

import json
import os
from datetime import datetime
from typing import Dict, Any
from visualization_engine import plot_brand_frequency, plot_feature_distribution, generate_wordcloud

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def _markdown_header(title: str):
    now = datetime.utcnow().isoformat() + "Z"
    return f"# Critical Discourse Analysis — {title}\n\n*Generated: {now}*\n\n"

def generate_markdown(analysis: Dict[str,Any], text_excerpt: str = "", title: str = "CDA_Report") -> str:
    md = []
    md.append(_markdown_header(title))
    md.append("## Quick Summary\n")
    md.append(analysis.get("summary", "Summary not provided") + "\n\n")
    md.append("## Key Metrics\n")
    # psych scores
    psych = analysis.get("psych_scores", {})
    for k,v in psych.items():
        md.append(f"- **{k.replace('_',' ').title()}**: {v}\n")
    md.append("\n## Brand Mentions\n")
    bc = analysis.get("brand_counts", {})
    md.append(json.dumps({k:v for k,v in bc.items() if v>0}, indent=2) + "\n\n")
    md.append("## Topics\n")
    for t in analysis.get("topics", []):
        md.append(f"- {t}\n")
    md.append("\n## Extracts / Evidence\n")
    md.append(text_excerpt[:2000] + "\n\n")
    md.append("## Recommendations\n")
    for r in analysis.get("recommendations", []):
        md.append(f"- {r}\n")
    return "\n".join(md)

def save_outputs(analysis_json: Dict[str,Any], markdown_str: str, filename_stem: str = "cda"):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    base = f"{filename_stem}_{ts}"
    json_path = os.path.join(OUTPUT_DIR, base + ".json")
    md_path = os.path.join(OUTPUT_DIR, base + ".md")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(analysis_json, jf, indent=2)
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write(markdown_str)
    # produce visuals (if data present)
    vis_paths = {}
    if "brand_counts" in analysis_json:
        vis_paths["brand_freq"] = plot_brand_frequency(analysis_json.get("brand_counts", {}), filename=base + "_brand.png")
    if "features" in analysis_json:
        vis_paths["feature_dist"] = plot_feature_distribution(analysis_json.get("features", {}), filename=base + "_features.png")
    # wordcloud from keywords
    kws = analysis_json.get("keyword_counts", {})
    if kws:
        vis_paths["wordcloud"] = generate_wordcloud(kws, filename=base + "_wordcloud.png")
    return {"json": json_path, "md": md_path, "visuals": vis_paths}
