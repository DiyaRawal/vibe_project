
"""
Input module: reading text inputs (lyrics, blog text), fetching transcripts (YouTube),
OCR helper for images, basic cleaning and tokenization utilities.

Optional features:
- youtube transcript extraction using youtube_transcript_api installed
- OCR via pytesseract installed
"""

import re
from typing import Optional, Dict, Any, List
import logging

# optional
try:
    from youtube_transcript_api import YouTubeTranscriptApi
except Exception:
    YouTubeTranscriptApi = None

try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None
    Image = None

# spaCy for dependency parsing (optional)
try:
    import spacy
    SPACY_NLP = spacy.load("en_core_web_sm")
except Exception:
    SPACY_NLP = None

logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def sentences(text: str) -> List[str]:
    # lightweight split
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

def simple_tokens(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z']+\b", text)

def fetch_youtube_transcript(video_url_or_id: str, lang: str = "en") -> Optional[str]:
    """
    If youtube_transcript_api is installed, return joined transcript.
    Accepts either full URL or video id.
    """
    if YouTubeTranscriptApi is None:
        logger.warning("youtube_transcript_api not installed.")
        return None
    # try extract id
    video_id = video_url_or_id.split("v=")[-1].split("&")[0] if "v=" in video_url_or_id else video_url_or_id
    try:
        segments = YouTubeTranscriptApi.get_transcript(video_id, languages=[lang])
        return "\n".join([seg.get("text","") for seg in segments])
    except Exception as e:
        logger.exception("Failed to fetch transcript: %s", e)
        return None

def ocr_image_bytes(image_bytes: bytes) -> str:
    if pytesseract is None or Image is None:
        raise RuntimeError("pytesseract or PIL not available")
    img = Image.open(io.BytesIO(image_bytes))
    text = pytesseract.image_to_string(img)
    return text

def dependency_parse(text: str) -> Optional[Any]:
    """Return spaCy doc or None if not available."""
    if SPACY_NLP is None:
        return None
    return SPACY_NLP(text)
