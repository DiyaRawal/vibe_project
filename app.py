from flask import Flask, render_template, request, jsonify
import requests, re
import xml.etree.ElementTree as ET
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter
import os, json
import openai
from datetime import datetime
from werkzeug.utils import secure_filename
import openai
# image + vision imports
from PIL import Image
import io
from werkzeug.utils import secure_filename
from transformers import pipeline
import base64
from datetime import datetime
from google import generativeai as genai   # pip install google-generativeai
# (some installs use `from google import genai` or `import google.generativeai as genai` — adapt if needed)

# Configure client (after you load env or .env)
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_KEY:
    try:
        genai.configure(api_key=GEMINI_KEY)   # method depends on client version
    except Exception:
        # some versions use genai_client = genai.Client() later — we handle inside route
        pass

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY  # optional when using OpenAI(api_key=...) below
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---------- NLTK Setup ----------
nltk.download("vader_lexicon", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

STOPWORDS = set(stopwords.words("english"))
sia = SentimentIntensityAnalyzer()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5 MB
ALLOWED_IMG_EXT = {"png","jpg","jpeg","webp"}
def allowed_file(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_IMG_EXT


# OpenAI config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    # In production you should fail fast or log properly
    print("[WARN] OPENAI_API_KEY not set; /generate_cda will fail until set.")
else:
    openai.api_key = OPENAI_API_KEY

# Model to use -- change via env if desired
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # change if needed

# Where to save generated markdowns (inside static so Flask can serve)
OUTPUT_FOLDER = os.path.join(app.static_folder or "static", "outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------- Lexicons ----------
BRANDS = ["gucci", "prada", "nike", "adidas", "louis vuitton", "lv", "versace", "armani", "chanel", "hermes"]
STATUS_WORDS = ["money", "cash", "rich", "wealth", "luxury", "gold", "diamond", "expensive", "status", "brand"]

# ---------- Transformers (best-effort init) ----------
from transformers import pipeline
try:
    sentiment_pipe = pipeline("sentiment-analysis")
    zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
except Exception:
    sentiment_pipe, zero_shot = None, None

# ---------- BERTopic / Gensim (optional) ----------
USE_BERTOPIC = False
try:
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
    topic_model = BERTopic(embedding_model=sentence_model, calculate_probabilities=True, verbose=False)
    USE_BERTOPIC = True
except Exception:
    USE_BERTOPIC = False

# ---------- Helper Functions ----------
def clean_text(text: str) -> str:
    text = text.strip()
    return re.sub(r"\s+", " ", text)

# Vision pipelines (lazy init)
_image_captioner = None
_zero_shot_img = None
import pytesseract
from PIL import Image

def ocr_text_from_image(img: Image.Image):
    return pytesseract.image_to_string(img)

def get_image_captioner():
    global _image_captioner
    if _image_captioner is None:
        # model choice can be changed; this one is good for captioning
        _image_captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base", device=-1)
    return _image_captioner

def get_zero_shot_image_classifier():
    global _zero_shot_img
    if _zero_shot_img is None:
        # CLIP-based zero-shot image classifier
        _zero_shot_img = pipeline("zero-shot-image-classification", model="openai/clip-vit-large-patch14", device=-1)
    return _zero_shot_img

def detect_brands_in_image(image: Image.Image, top_k: int = 5):
    """
    Runs image captioning and zero-shot classification across known brand labels.
    Returns:
      {
        "caption": "...",
        "zs_predictions": [{"label": label, "score": float}, ...],
        "explicit_mentions": [...]   # labels above threshold
      }
    """
    captioner = get_image_captioner()
    zs = get_zero_shot_image_classifier()

    # Caption
    try:
        caption_out = captioner(image)
        # pipeline returns list of dicts with 'generated_text' or similar
        if isinstance(caption_out, list) and caption_out:
            caption = caption_out[0].get("generated_text") or caption_out[0].get("caption") or str(caption_out[0])
        else:
            caption = str(caption_out)
    except Exception as e:
        caption = ""

    # Zero-shot classification against BRANDS (plus "no brand")
    candidate_labels = BRANDS.copy()
    candidate_labels.append("no brand visible")
    try:
        zs_out = zs(image, candidate_labels)
        # zs_out is list of dicts: each prediction has label & score; some pipelines return list of labels+scores
        # Normalize to list of {label, score}
        zs_preds = []
        if isinstance(zs_out, dict) and "labels" in zs_out and "scores" in zs_out:
            for lab, sc in zip(zs_out["labels"], zs_out["scores"]):
                zs_preds.append({"label": lab, "score": float(sc)})
        elif isinstance(zs_out, list):
            # sometimes returns list of top predictions
            for item in zs_out:
                lab = item.get("label") or item.get("sequence") or str(item)
                sc = item.get("score", 0.0)
                zs_preds.append({"label": lab, "score": float(sc)})
        else:
            zs_preds = [{"label": str(zs_out), "score": 0.0}]
    except Exception as e:
        zs_preds = []

    # choose explicit mentions with threshold
    explicit = [p["label"] for p in zs_preds if p["score"] >= 0.35 and p["label"].lower() != "no brand visible"]
    # sort preds by score desc
    zs_preds = sorted(zs_preds, key=lambda x: x["score"], reverse=True)[:top_k]

    return {"caption": caption, "zs_predictions": zs_preds, "explicit_mentions": explicit}


def extract_keywords(text, n=10):
    words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", text)]
    words = [w for w in words if w not in STOPWORDS]
    return Counter(words).most_common(n)

def lda_topics(doc_text: str, num_topics=5):
    import gensim
    from gensim import corpora
    tokens = []
    sents = sent_tokenize(doc_text)
    for s in sents:
        words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", s)]
        words = [w for w in words if w not in STOPWORDS]
        tokens.append(words)
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(t) for t in tokens]
    if len(dictionary) == 0:
        return []
    lda = gensim.models.LdaModel(
        corpus=corpus, id2word=dictionary, num_topics=min(num_topics, max(1, len(dictionary))), passes=5, random_state=42
    )
    topics = []
    for tid in range(min(num_topics, lda.num_topics)):
        terms = lda.show_topic(tid, topn=8)
        topics.append({"topic_id": tid, "words": [t for t, _ in terms]})
    return topics

# ---------- Routes ----------
@app.route("/")
def dashboard():
    # keep your current dashboard data/template unchanged
    data = {
        "fast_fashion": {
            "brands": ["H&M", "UNIQLO"],
            "dead_stock": [18, 15],
            "sales_volume": [1000, 900],
            "avg_purchase": {"18-25": 15, "26-40": 10, "40+": 6},
            "return_rates": {"size": 40, "quality": 35, "impulse": 25},
            "water_use": [2700, 2000],
            "co2": [6, 5],
            "waste": {"recycled": 1, "landfilled": 70, "other": 29},
            "animal_use": "Certified wool, leather, down (no fur/exotics)"
        },
        "luxury": {
            "brands": ["Ralph Lauren", "LVMH"],
            "dead_stock": [8, 5],
            "sales_volume": [500, 1200],
            "avg_purchase": {"18-25": 5, "26-40": 8, "40+": 10},
            "return_rates": {"size": 20, "quality": 50, "impulse": 30},
            "water_use": [3500, 4000],
            "co2": [20, 18],
            "waste": {"recycled": 41, "landfilled": 2, "other": 57},
            "animal_use": "RWS wool, RDS down, exotic leather (certified)"
        }
    }
    return render_template("dashboard.html", data=data)

@app.route("/psychology")
def psychology():
    return render_template("psychology.html")

@app.route("/playground")
def playground():
    return render_template("playground.html")

# ---------- Option B: layout_config.json-aware route ----------
@app.route("/psychology_charts")
def psychology_charts():
    """
    Returns JSON listing of Plotly JSON files located under:
      static/graphs/
    Each item: { "file": "/static/graphs/<fname>.json", "name": "<pretty name>", "layout": "full|half|auto" }
    Layout logic:
      - If static/graphs/layout_config.json exists and maps the filename -> "full"|"half" then we return that.
      - Otherwise layout defaults to "auto" (client can fallback to keyword heuristics).
    """
    charts = []
    json_dir = os.path.join(app.static_folder or "static", "graphs")
    # Load layout config if present
    layout_cfg = {}
    cfg_path = os.path.join(json_dir, "layout_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                layout_cfg = json.load(fh)
        except Exception:
            layout_cfg = {}

    if os.path.isdir(json_dir):
        for fname in sorted(os.listdir(json_dir)):
            if fname.lower().endswith(".json"):
                # Skip the config file itself if listed
                if fname == "layout_config.json":
                    continue
                layout_choice = layout_cfg.get(fname, "auto")  # "full" | "half" | "auto"
                charts.append({
                    "file": f"/static/graphs/{fname}",
                    "name": fname.rsplit(".", 1)[0].replace("_", " ").title(),
                    "layout": layout_choice
                })
    return jsonify({"charts": charts})

# ---------- Lyrics + Blog analyzer endpoints (unchanged) ----------
@app.route("/get_lyrics", methods=["POST"])
def get_lyrics():
    song_name = (request.json.get("song") or "").strip()
    if not song_name:
        return jsonify({"error": "No song provided"}), 400
    try:
        if "-" in song_name:
            artist, title = [x.strip() for x in song_name.split("-", 1)]
        else:
            return jsonify({"error": "Please use format: Artist - Title (e.g., Adele - Hello)"}), 400

        lyrics = None
        try:
            url = f"https://api.lyrics.ovh/v1/{artist}/{title}"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                lyrics = data.get("lyrics")
        except Exception:
            pass

        if not lyrics:
            try:
                url = f"http://api.chartlyrics.com/apiv1.asmx/SearchLyricDirect?artist={artist}&song={title}"
                resp = requests.get(url, timeout=5)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.content)
                    ns = {"c": "http://api.chartlyrics.com/"}
                    lyric_el = root.find("c:Lyric", ns)
                    if lyric_el is not None:
                        lyrics = lyric_el.text
            except Exception:
                pass

        if not lyrics:
            return jsonify({"error": "Lyrics not available from sources"}), 404

        clean_lyrics = re.sub(r"[^A-Za-z\s]", " ", lyrics.lower())
        words = [w for w in clean_lyrics.split() if len(w) > 3]

        mentions = [b for b in BRANDS if b in clean_lyrics]
        materialism_count = sum(1 for w in words if w in STATUS_WORDS)
        materialism_score = round((materialism_count / max(1, len(words))) * 100, 2)
        sentiment = sia.polarity_scores(lyrics)
        label = "positive" if sentiment["compound"] > 0.05 else "negative" if sentiment["compound"] < -0.05 else "neutral"
        hf_sentiment = None
        if sentiment_pipe:
            try:
                hf_sentiment = sentiment_pipe(lyrics[:512])[0]
            except Exception:
                pass

        return jsonify({
            "song": f"{artist} - {title}",
            "lyrics": lyrics,
            "analysis": {
                "sentiment": label,
                "sentiment_score": round(sentiment["compound"], 3),
                "hf_sentiment": hf_sentiment,
                "materialism_score": materialism_score,
                "mentions": mentions
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/analyze_blog", methods=["POST"])
def analyze_blog():
    try:
        text = request.json.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        import re, collections
        clean_text = re.sub(r"[^A-Za-z\s]", " ", text.lower())
        words = [w for w in clean_text.split() if len(w) > 3]

        from transformers import pipeline
        sentiment_pipe = pipeline("sentiment-analysis")
        sent = sentiment_pipe(text[:512])[0]
        sentiment_label = sent["label"]
        sentiment_score = sent["score"]

        stopwords = {"the","and","for","that","with","from","this","have","been","will","they","them","then","about","your","you","their"}
        freq = collections.Counter([w for w in words if w not in stopwords])
        common = [w for w, _ in freq.most_common(10)]

        topics = []
        for i in range(0, len(common), 3):
            group = common[i:i+3]
            if group:
                topics.append(" ".join(group))

        materialism_words = {"buy","brand","luxury","fashion","style","money"}
        social_words = {"compare","trend","status","influencer","peer","popular"}
        impulse_words = {"now","hurry","instant","quick","today"}
        moral_words = {"sustain","ethical","green","responsible","recycle"}

        def count_in(text, vocab):
            return sum(1 for w in words if w in vocab)

        features = {
            "Materialism": count_in(words, materialism_words),
            "Social Comparison": count_in(words, social_words),
            "Impulse Cues": count_in(words, impulse_words),
            "Moral Appeals": count_in(words, moral_words)
        }

        return jsonify({
            "sentiment": sentiment_label,
            "sentiment_score": round(sentiment_score, 3),
            "topics": topics,
            "features": features,
            "keywords": common
        })
    except Exception as e:
        return jsonify({"error": str(e)})

# CDA prompt: requests JSON then '---' then Markdown report for the given text.
CDA_PROMPT_TEMPLATE = r"""
You are a Critical Discourse Analyst and Consumer Psychology Researcher specializing in
fast fashion, luxury branding, materialism, identity construction, and persuasive design.

Your task:
Given the following TEXT, produce a detailed Critical Discourse Analysis (CDA) across multiple frameworks.

Return a response that contains:
1) A JSON object exactly matching the schema described below.
2) Then a line containing three hyphens `---`
3) Then a readable Markdown report (headings, quotes, short paragraphs) that researchers can download.

JSON schema (strict top-level key "analysis"):
{
  "analysis": {
    "fairclough_3d_model": { "textual_analysis": "...", "discursive_practice": "...", "social_practice": "...",
      "status_appeals": [], "identity_construction_signals": [], "normalization_of_overconsumption": [], "moral_disengagement_patterns": [] },
    "van_dijk_ideological_square": { "in_group_repr":"", "out_group_repr":"", "positive_self_presentation": [], "negative_other_presentation": [], "minimized_negative_impacts": [], "social_comparison_cues": [] },
    "foucauldian_discourse": { "power_relations":"", "self_surveillance_signals": [], "beauty_body_norms": [], "discipline_mechanisms": [] },
    "social_semiotics": { "symbols_used": [], "luxury_signifiers": [], "color_imagery": [], "aesthetic_language": [], "exclusivity_or_accessibility_signals": [] },
    "narrative_analysis": { "narrative_structure":"", "protagonist_role":"", "antagonist_role":"", "brand_as_hero_or_solution":"", "identity_arc":"" },
    "psychological_constructs": {
      "materialism": { "description":"", "evidence": [], "score_0_to_1": 0.0 },
      "social_comparison": { "signals": [], "triggers": ["FOMO","insecurity","conformity pressure"], "score_0_to_1": 0.0 },
      "identity_construction": { "description":"", "phrases_indicating_identity": [], "score_0_to_1": 0.0 },
      "impulse_urgency_cues": { "phrases": [], "type": [], "score_0_to_1": 0.0 },
      "moral_appeals_or_disengagement": { "greenwashing_signals": [], "prestige_morality": [], "normalization_of_disposability": [], "score_0_to_1": 0.0 },
      "emotional_tone": { "primary_emotions": [], "secondary_emotions": [], "emotion_intensity_score": 0.0 }
    },
    "nlp_structured_analysis": {
      "keyword_clusters": {
        "materialism_keywords": [], "luxury_keywords": [], "impulse_keywords": [], "social_comparison_keywords": [], "sustainability_or_greenwashing_keywords": []
      },
      "zero_shot_label_estimates": { "materialism":0.0, "social_comparison":0.0, "impulse_buying":0.0, "identity_persuasion":0.0, "empowerment":0.0, "sustainability":0.0, "guilt":0.0, "envy":0.0, "luxury_aspiration":0.0 },
      "topic_model_like_insights": [], "rhetorical_devices": []
    },
    "overall_cda_interpretation": {
      "core_psychological_mechanisms":"", "consumer_manipulation_strategies": [], "constructed_identity": "", "social_hierarchy_reinforcement": "", "emotional_and_behavioral_impacts": [], "ethical_or_sustainability_implications": "", "summary_in_one_sentence":""
    }
  }
}

VERY IMPORTANT:
- Return the JSON exactly first (no leading commentary).
- After the JSON, include a line with three hyphens `---` then a Markdown analysis suitable for download.
- Use only evidence from the provided text; include quoted fragments as evidence for claims.
- Scores must be numbers between 0.0 and 1.0.
- If a field does not apply, use null or an empty list.
- Now analyze the text below.
TEXT:
<<<{text}>>>
"""
@app.route("/generate_cda", methods=["POST"])
def generate_cda():
    """
    Accepts JSON: { "text": "...", "title": "Optional Title" }
    Calls OpenAI (new python client) to generate CDA JSON + Markdown, saves Markdown under static/outputs/,
    and returns {"file_url": "/static/outputs/<filename.md>"} or error messages.
    """
    # basic checks
    if not OPENAI_API_KEY:
        return jsonify({"error": "Server missing OPENAI_API_KEY"}), 500

    data = request.get_json() or {}
    text = (data.get("text") or "").strip()
    title = (data.get("title") or "CDA_Report").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    # safe prompt assembly (avoid str.format on a template with many braces)
    MAX_INPUT_CHARS = 12000
    if len(text) > MAX_INPUT_CHARS:
        text_for_prompt = text[:MAX_INPUT_CHARS] + "\n\n[TEXT_TRUNCATED]"
    else:
        text_for_prompt = text

    prompt = CDA_PROMPT_TEMPLATE.replace("{text}", text_for_prompt)

    try:
        # new OpenAI client usage (openai>=1.0.0)
        client = openai.OpenAI(api_key=OPENAI_API_KEY)

        # create chat completion (new API surface)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=2500,
        )

        # Extract model text (safely)
        # depending on model/response shape, choose first choice
        model_output = ""
        if resp and getattr(resp, "choices", None):
            # choices might be list-like of objects
            first = resp.choices[0]
            # some responses include .message.content
            if getattr(first, "message", None) and getattr(first.message, "content", None):
                model_output = first.message.content
            elif isinstance(first, dict) and "message" in first and "content" in first["message"]:
                model_output = first["message"]["content"]
            elif isinstance(first, dict) and "content" in first:
                model_output = first["content"]
            else:
                # fallback to string representation
                model_output = str(first)
        else:
            return jsonify({"error": "OpenAI returned empty response"}), 500

    except Exception as e:
        # return the actual error message for debugging (trim long traces)
        msg = str(e)
        if len(msg) > 1000:
            msg = msg[:1000] + "..."
        return jsonify({"error": f"OpenAI API error: {msg}"}), 500

    # Extract markdown after separator '---' if present
    markdown_part = None
    if "\n---\n" in model_output:
        markdown_part = model_output.split("\n---\n", 1)[1].strip()
    elif "\r\n---\r\n" in model_output:
        markdown_part = model_output.split("\r\n---\r\n", 1)[1].strip()
    elif "\n---" in model_output:
        markdown_part = model_output.split("\n---", 1)[1].strip()
    else:
        # fallback: if there's any markdown-style headers, use the whole output
        markdown_part = model_output.strip()

    # sanitize filename
    safe_title = secure_filename(title) or "CDA_Report"
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{safe_title}_{timestamp}.md"
    file_path = os.path.join(OUTPUT_FOLDER, filename)

    try:
        with open(file_path, "w", encoding="utf-8") as fh:
            fh.write(markdown_part)
    except Exception as e:
        return jsonify({"error": f"Failed to save file: {str(e)}"}), 500

    # return download URL (Flask serves static/outputs)
    file_url = f"/static/outputs/{filename}"
    return jsonify({"file_url": file_url, "filename": filename})


# Replace the old generate_cda_with_gemini route with this robust version
@app.route("/generate_cda_with_gemini", methods=["POST"])
def generate_cda_with_gemini():
    """
    Try: Gemini (google.generativeai) multimodal call.
    On failure (quota / ResourceExhausted / other), FALL BACK to local vision + OpenAI LLM pipeline.
    Returns JSON: { file_url, filename, raw_response_preview } or {"error":...}
    """
    import io, base64, traceback
    from PIL import Image

    # Helpers for fallback local processing
    def local_vision_findings_from_filebytes(img_bytes):
        findings_lines = []
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return {"error": f"Failed to open image locally: {e}"}

        # 1) Caption using BLIP if installed
        caption = ""
        try:
            from transformers import pipeline
            captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base", device=-1)
            out = captioner(img)
            caption = out[0].get("generated_text") or out[0].get("caption") or str(out[0])
        except Exception as e:
            caption = ""
        findings_lines.append(f"Caption: {caption}")

        # 2) OCR (pytesseract) if available
        ocr_text = ""
        try:
            import pytesseract
            ocr_text = pytesseract.image_to_string(img)
        except Exception:
            ocr_text = ""
        if ocr_text:
            findings_lines.append(f"OCR text: {ocr_text.strip()}")

        # 3) Zero-shot image classification using CLIP if available
        try:
            from transformers import pipeline
            zs = pipeline("zero-shot-image-classification", model="openai/clip-vit-large-patch14", device=-1)
            candidate_labels = BRANDS + ["no brand visible"]
            preds = zs(img, candidate_labels)
            # normalize to top K
            top_preds = []
            if isinstance(preds, list):
                for p in preds[:8]:
                    lab = p.get("label") if isinstance(p, dict) else str(p)
                    sc = p.get("score", 0.0) if isinstance(p, dict) else 0.0
                    top_preds.append(f"{lab}:{sc:.3f}")
            if top_preds:
                findings_lines.append("Zero-shot preds: " + ", ".join(top_preds))
        except Exception:
            # silently ignore missing zero-shot
            pass

        return {"findings_text": "\n".join(findings_lines)}

    # Helper: call OpenAI with prompt (new client) and save markdown
    def call_openai_and_save_markdown(prompt_text, title="Image_CDA"):
        try:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=0.0,
                max_tokens=2500,
            )
            # extract textual model output robustly
            model_output = ""
            if resp and getattr(resp, "choices", None):
                first = resp.choices[0]
                if getattr(first, "message", None) and getattr(first.message, "content", None):
                    model_output = first.message.content
                elif isinstance(first, dict) and "message" in first and "content" in first["message"]:
                    model_output = first["message"]["content"]
                elif isinstance(first, dict) and "content" in first:
                    model_output = first["content"]
                else:
                    model_output = str(first)
            else:
                model_output = str(resp)

        except Exception as e:
            return {"error": f"OpenAI call failed: {type(e).__name__}: {str(e)[:1000]}"}

        # Extract markdown after '---' (if present)
        if isinstance(model_output, str):
            if "\n---\n" in model_output:
                markdown_part = model_output.split("\n---\n", 1)[1].strip()
            elif "\r\n---\r\n" in model_output:
                markdown_part = model_output.split("\r\n---\r\n", 1)[1].strip()
            elif "\n---" in model_output:
                markdown_part = model_output.split("\n---", 1)[1].strip()
            else:
                markdown_part = model_output.strip()
        else:
            markdown_part = str(model_output)

        # Save markdown
        safe_title = secure_filename(title) or "Image_CDA"
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        out_filename = f"{safe_title}_{ts}.md"
        out_path = os.path.join(OUTPUT_FOLDER, out_filename)
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(markdown_part)
        except Exception as e:
            return {"error": f"Failed to save file: {str(e)}"}

        return {"file_url": f"/static/outputs/{out_filename}", "filename": out_filename, "raw_response_preview": model_output[:2000]}

    # --- Begin route logic ---
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    title = (request.form.get("title") or "Image_CDA").strip()

    img_bytes = f.read()

    # First, try Gemini via installed google.generativeai (v0.8.x style)
    tried_gemini = False
    gemini_error = None
    try:
        import google.generativeai as genai
        # configure if possible
        try:
            if hasattr(genai, "configure"):
                genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        except Exception:
            pass

        ModelCls = getattr(genai, "GenerativeModel", None)
        if ModelCls:
            tried_gemini = True
            model_name = os.getenv("GEMINI_MODEL", "gemini-3-pro")
            from PIL import Image
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            model = ModelCls(model_name)
            # call the multi-modal generate
            resp = model.generate_content([(
                "You are a Critical Discourse Analyst. Analyze the image provided and output JSON under key 'analysis', then '---', then a Markdown report. Do not invent facts. Quote any readable text."
            ), pil_img])
            # extract model text
            model_text = None
            if hasattr(resp, "text") and resp.text:
                model_text = resp.text
            else:
                # attempt other shapes
                try:
                    choices = getattr(resp, "choices", None) or (resp.get("choices") if isinstance(resp, dict) else None)
                    if choices and len(choices) > 0:
                        first = choices[0]
                        model_text = getattr(first, "message", None) and getattr(first.message, "content", None) or (first.get("message", {}).get("content") if isinstance(first, dict) else None) or str(first)
                except Exception:
                    model_text = str(resp)
            # success -> save and return
            if model_text is None:
                model_text = str(resp)
            # Extract markdown and save (reuse call_openai_and_save_markdown-like logic for saving)
            if "\n---\n" in model_text:
                markdown_part = model_text.split("\n---\n", 1)[1].strip()
            elif "\r\n---\r\n" in model_text:
                markdown_part = model_text.split("\r\n---\r\n", 1)[1].strip()
            elif "\n---" in model_text:
                markdown_part = model_text.split("\n---", 1)[1].strip()
            else:
                markdown_part = model_text.strip()
            safe_title = secure_filename(title) or "Image_CDA"
            ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            out_filename = f"{safe_title}_{ts}.md"
            out_path = os.path.join(OUTPUT_FOLDER, out_filename)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(markdown_part)
            return jsonify({"file_url": f"/static/outputs/{out_filename}", "filename": out_filename, "raw_response_preview": model_text[:2000]})
        else:
            # genai installed but no GenerativeModel class — skip
            tried_gemini = False
            gemini_error = "google.generativeai installed but GenerativeModel not found"
    except Exception as e:
        # If it looks like a quota/resource error, capture message and fall through to fallback
        gemini_error = f"{type(e).__name__}: {str(e)[:1000]}"
        # log for server console
        app.logger.warning("Gemini call failed; falling back to local vision. Error: %s", gemini_error)

    # --- FALLBACK PATH: local vision -> OpenAI LLM ---
    # Build findings from local vision
    local_find = local_vision_findings_from_filebytes(img_bytes)
    if "error" in local_find:
        return jsonify({"error": f"Both Gemini failed ({gemini_error}) and local vision failed: {local_find['error']}"}), 500

    findings_text = "Image findings (local analysis):\n" + local_find.get("findings_text", "")
    # Compose final prompt using your existing CDA_PROMPT_TEMPLATE if present; otherwise minimal prompt
    try:
        # Use CDA_PROMPT_TEMPLATE if defined; otherwise a default wrapper
        prompt_template = globals().get("CDA_PROMPT_TEMPLATE")
        if prompt_template and "{text}" in prompt_template:
            prompt = prompt_template.replace("{text}", findings_text)
        else:
            prompt = (
                "You are a Critical Discourse Analyst. Based on the following image findings, produce:\n"
                "1) A JSON under top-level key 'analysis'.\n"
                "2) A line '---'.\n"
                "3) A Markdown report summarizing psychological impacts and recommendations.\n\n"
                f"{findings_text}"
            )
    except Exception:
        prompt = (
            "You are a Critical Discourse Analyst. Based on the following image findings, produce:\n"
            "1) A JSON under top-level key 'analysis'.\n"
            "2) A line '---'.\n"
            "3) A Markdown report summarizing psychological impacts and recommendations.\n\n"
            f"{findings_text}"
        )

    # Call OpenAI + save
    openai_result = call_openai_and_save_markdown(prompt, title=title)
    # If OpenAI failed, report both errors
    if "error" in openai_result:
        return jsonify({"error": f"Gemini error: {gemini_error}. OpenAI fallback error: {openai_result['error']}"}), 500

    # Return fallback result, also include gemini_error for context
    out = dict(openai_result)
    out["gemini_fallback_error"] = gemini_error
    return jsonify(out)


@app.route("/analyze_image", methods=["POST"])
def analyze_image():
    """
    Accepts multipart form-data with 'image' file. Optionally 'title' field.
    1) Runs local image captioning + zero-shot brand detection.
    2) Constructs a textual prompt summarizing detections.
    3) Calls OpenAI to produce CDA Markdown (saves to static/outputs).
    4) Returns { file_url, filename, detections } JSON.
    """
    if not OPENAI_API_KEY:
        return jsonify({"error": "Server missing OPENAI_API_KEY"}), 500

    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    title = (request.form.get("title") or "Image_CDA").strip()
    filename_safe = secure_filename(f.filename)
    try:
        img_bytes = f.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Failed to read image: {str(e)}"}), 400

    # Run local vision analysis
    try:
        detections = detect_brands_in_image(img, top_k=10)
    except Exception as e:
        detections = {"caption": "", "zs_predictions": [], "explicit_mentions": []}

    # Build textual prompt for OpenAI using the CDA template but focused on image
    # We'll create an "image findings" block with caption + top predictions
    findings_text_lines = [
        "Image findings:",
        f"- Caption (auto-generated): {detections.get('caption','')}",
        "- Zero-shot brand predictions (label:score):"
    ]
    for p in detections.get("zs_predictions", []):
        findings_text_lines.append(f"  - {p['label']}: {p['score']:.3f}")
    if detections.get("explicit_mentions"):
        findings_text_lines.append(f"- Explicit brand mentions: {', '.join(detections['explicit_mentions'])}")
    else:
        findings_text_lines.append("- Explicit brand mentions: None detected")

    findings_text = "\n".join(findings_text_lines)

    # Construct final prompt: reuse your CDA_PROMPT_TEMPLATE but we will pass the image findings
    # We'll keep the same requirement: JSON then '---' then Markdown.
    # Create a short prompt that instructs the model to analyze the visual discourse and psychological impact.
    image_cda_prompt = f"""
You are a Critical Discourse Analyst and Consumer Psychology Researcher specializing in fast fashion and luxury branding.

Below are automated *image findings* (caption + brand detection results). Based only on these findings (quote evidence where possible),
produce a Critical Discourse Analysis focused on psychological impacts: materialism, social comparison, identity construction,
impulse/urgency cues, moral disengagement, and emotional tone.

Return a response where you first output a JSON object under top-level key "analysis" (same schema as before is fine, but you can shorten),
then a line with three hyphens '---', then a human-readable Markdown report suitable for download.

Image findings:
{findings_text}

Important: Do not invent details about the image beyond what's provided. Use the caption and brand predictions as the sole evidence.
"""

    # Call OpenAI (new client)
    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": image_cda_prompt}],
            temperature=0.0,
            max_tokens=2000,
        )
        # Extract model text (similar logic as generate_cda)
        model_output = ""
        if resp and getattr(resp, "choices", None):
            first = resp.choices[0]
            if getattr(first, "message", None) and getattr(first.message, "content", None):
                model_output = first.message.content
            elif isinstance(first, dict) and "message" in first and "content" in first["message"]:
                model_output = first["message"]["content"]
            else:
                model_output = str(first)
        else:
            return jsonify({"error": "OpenAI returned empty response"}), 500
    except Exception as e:
        return jsonify({"error": f"OpenAI API error: {str(e)}"}), 500

    # Extract markdown after '---'
    if "\n---\n" in model_output:
        markdown_part = model_output.split("\n---\n", 1)[1].strip()
    elif "\n---" in model_output:
        markdown_part = model_output.split("\n---", 1)[1].strip()
    else:
        markdown_part = model_output.strip()

    # Save markdown
    safe_title = secure_filename(title) or "Image_CDA"
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_filename = f"{safe_title}_{ts}.md"
    out_path = os.path.join(OUTPUT_FOLDER, out_filename)
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(markdown_part)
    except Exception as e:
        return jsonify({"error": f"Failed to save file: {str(e)}"}), 500

    file_url = f"/static/outputs/{out_filename}"
    return jsonify({"file_url": file_url, "filename": out_filename, "detections": detections})


# Example uploaded screenshot path for your reference (from conversation)
SAMPLE_UPLOADED_FILE = "D:/vibe_project/vibe_project/static/logo.png"

if __name__ == "__main__":
    app.run(debug=True)
