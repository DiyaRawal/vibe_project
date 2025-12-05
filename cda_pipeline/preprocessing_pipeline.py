"""
Preprocessing pipeline:
- Text normalization
- Keyword extraction
- Topic modelling wrapper (BERTopic preferred, gensim LDA fallback)
- Image captioning & CLIP-based brand hints (optional)
- Build unified text block (concat transcript + description + OCR + captions)
"""

import logging
from collections import Counter
from typing import List, Dict, Any, Optional
import re
from input_module import clean_text, sentences, simple_tokens
logger = logging.getLogger(__name__)

# optional heavy libraries
try:
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    BERTOPIC_AVAILABLE = True
except Exception:
    BERTOPIC_AVAILABLE = False

try:
    import gensim
    from gensim import corpora
    GENSIM_AVAILABLE = True
except Exception:
    GENSIM_AVAILABLE = False

# For CLIP/BLIP image captioning (optional)
try:
    from transformers import pipeline
    IMG_CAPTION_PIPE = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    ZERO_SHOT_IMG = pipeline("zero-shot-image-classification", model="openai/clip-vit-large-patch14")
except Exception:
    IMG_CAPTION_PIPE = None
    ZERO_SHOT_IMG = None

FAST_TERMS = ["fast fashion","fast-fashion","ultra fast","cheap","disposable","trend cycle","impulse buy","mass-produced"]
LUXURY_TERMS = ["luxury","couture","artisan","handmade","bespoke","limited edition","premium","exclusive","heritage"]

def extract_keywords(text: str, top_n: int = 15) -> List[tuple]:
    tokens = [t.lower() for t in simple_tokens(text) if len(t) > 2]
    tokens = [t for t in tokens if t not in set(["the","and","for","with","from","this","that"])]
    freq = Counter(tokens)
    return freq.most_common(top_n)

def topic_model(text: str, n_topics: int = 5) -> List[Dict[str, Any]]:
    sents = sentences(text)
    if BERTOPIC_AVAILABLE and len(sents) > 1:
        try:
            emb_model = SentenceTransformer("all-MiniLM-L6-v2")
            topic_model = BERTopic(embedding_model=emb_model, calculate_probabilities=False, verbose=False)
            topics, probs = topic_model.fit_transform(sents)
            infos = []
            topic_info = topic_model.get_topic_info()
            for row in topic_info.head(n_topics).to_dict(orient="records"):
                tid = row.get("Topic")
                if tid == -1: continue
                kw = [w for w,_ in topic_model.get_topic(tid)]
                infos.append({"topic_id": int(tid), "keywords": kw})
            return infos
        except Exception as e:
            logger.exception("BERTopic failed: %s", e)
            # fallback to LDA below
    if GENSIM_AVAILABLE:
        try:
            tokenized = [[w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", s)] for s in sents if s]
            tokenized = [[w for w in sent if w not in STOPWORDS] for sent in tokenized]
            dictionary = corpora.Dictionary(tokenized)
            corpus = [dictionary.doc2bow(t) for t in tokenized]
            if len(dictionary) == 0:
                return []
            lda = gensim.models.LdaModel(corpus=corpus, id2word=dictionary, num_topics=min(n_topics, max(1,len(dictionary))), passes=5, random_state=42)
            topics = []
            for tid in range(min(n_topics, lda.num_topics)):
                terms = lda.show_topic(tid, topn=8)
                topics.append({"topic_id": tid, "keywords": [t for t,_ in terms]})
            return topics
        except Exception as e:
            logger.exception("LDA failed: %s", e)
            return []
    # fallback micro-topics: chunk top keywords
    kw = extract_keywords(text, top_n=12)
    out = []
    kws = [k for k,_ in kw]
    for i in range(0, len(kws), 3):
        out.append({"topic_id": i//3, "keywords": kws[i:i+3]})
    return out

def image_caption_and_brand_hints(image_pil):
    """If transformers captioner and zero-shot image classification available, produce a caption and brand hints"""
    caption = None
    zs_preds = []
    if IMG_CAPTION_PIPE:
        try:
            out = IMG_CAPTION_PIPE(image_pil)
            if isinstance(out, list) and out:
                caption = out[0].get("generated_text") or out[0].get("caption") or str(out[0])
            else:
                caption = str(out)
        except Exception as e:
            logger.exception("image caption failed: %s", e)
    if ZERO_SHOT_IMG:
        try:
            labels = ["nike","adidas","gucci","prada","h&m","zara","louis vuitton","chanel","hermes"]
            preds = ZERO_SHOT_IMG(image_pil, labels)
            # normalize
            if isinstance(preds, list):
                zs_preds = preds[:5]
        except Exception as e:
            logger.exception("zero-shot image failed: %s", e)
    return {"caption": caption, "zero_shot_predictions": zs_preds}

def build_unified_text_block(*parts: Optional[str]) -> str:
    parts = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(parts)
