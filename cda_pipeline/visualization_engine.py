
"""
Visualization engine for charts. Produces PNG files saved to outputs/ directory.
Uses matplotlib, seaborn, and wordcloud (if available).

Functions:
- plot_sentiment_pie
- plot_brand_frequency_bar
- plot_feature_distribution
- generate_wordcloud
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import json
from typing import Dict, Any

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set(style="whitegrid")

def plot_brand_frequency(brand_counts: Dict[str,int], filename="brand_freq.png"):
    items = sorted(brand_counts.items(), key=lambda x: x[1], reverse=True)
    names = [n for n,_ in items if _>0]
    vals = [v for _,v in items if v>0]
    if not names:
        # create empty placeholder
        fig = plt.figure(figsize=(6,3))
        plt.text(0.5,0.5,"No brand mentions", ha="center", va="center")
        out = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=vals, y=names, ax=ax)
    ax.set_xlabel("Mentions")
    ax.set_ylabel("")
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

def plot_feature_distribution(features: Dict[str,int], filename="feature_dist.png"):
    names = list(features.keys())
    vals = list(features.values())
    fig, ax = plt.subplots(figsize=(6,4))
    sns.barplot(x=vals, y=names, ax=ax)
    ax.set_xlabel("Counts")
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

def generate_wordcloud(keywords: Dict[str,int], filename="wordcloud.png"):
    wc = WordCloud(width=800, height=400, background_color="white")
    wc.generate_from_frequencies(keywords)
    outpath = os.path.join(OUTPUT_DIR, filename)
    wc.to_file(outpath)
    return outpath
