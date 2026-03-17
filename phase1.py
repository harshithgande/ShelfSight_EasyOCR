import os
import json
import cv2
import numpy as np
import easyocr
from openai import OpenAI
from flask import Blueprint, request, jsonify

# ── EasyOCR reader (loaded once at import time — slow first load is normal) ──
reader = easyocr.Reader(['en'])

# ── OpenAI client ─────────────────────────────────────────────────────────────
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "YOUR_API_KEY_HERE"))

# ── Blueprint (plugs into Person 1's Flask app) ───────────────────────────────
phase1_bp = Blueprint('phase1', __name__)


def extract_text_positions(image_bytes: bytes) -> list[dict]:
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — check the file format.")

    img_width = img.shape[1]
    results = reader.readtext(img)

    words = []
    for (bbox, text, confidence) in results:
        if confidence > 0.4:
            x_centre = (bbox[0][0] + bbox[2][0]) / 2
            position = round(x_centre / img_width, 3)
            words.append({'text': text, 'position': position})

    return words


def match_item_to_label(words: list[dict], item_query: str) -> dict:
    if not words:
        return {"label": item_query, "position": 0.5}

    word_list = '\n'.join([f"{w['text']} (position: {w['position']})" for w in words])

    prompt = f"""A visually impaired user is looking for: {item_query}

These are all the words visible in a grocery store aisle photo, along with their \
horizontal positions in the image (0.0 = far left, 1.0 = far right):

{word_list}

Your task:
1. Identify which word or short phrase is most likely an aisle section sign or \
   shelf label that indicates where "{item_query}" would be found.
2. Prefer overhead aisle signs (e.g. "Beverages", "Soft Drinks", "Aisle 4") \
   over brand names or unrelated words.
3. Return ONLY a JSON object with exactly two keys — nothing else, no explanation:
   {{"label": "the matching word or phrase", "position": 0.00}}

If no word clearly matches, return the word closest to the centre of the image.
"""

    response = client.chat.completions.create(
        model='gpt-4o',
        max_tokens=100,
        messages=[{'role': 'user', 'content': prompt}]
    )

    raw = response.choices[0].message.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    result = json.loads(raw)

    if 'label' not in result or 'position' not in result:
        raise ValueError(f"Unexpected response shape: {result}")

    return result


@phase1_bp.route('/phase1', methods=['POST'])
def phase1():
    if 'image' not in request.files:
        return jsonify({"error": "Missing 'image' file field."}), 400

    item_query = request.form.get('item', '').strip()
    if not item_query:
        return jsonify({"error": "Missing 'item' form field."}), 400

    image_bytes = request.files['image'].read()
    if not image_bytes:
        return jsonify({"error": "Image file is empty."}), 400

    try:
        words = extract_text_positions(image_bytes)
    except Exception as e:
        return jsonify({"error": f"OCR failed: {str(e)}"}), 500

    if not words:
        return jsonify({"label": item_query, "position": 0.5}), 200

    try:
        result = match_item_to_label(words, item_query)
    except json.JSONDecodeError:
        fallback = max(words, key=lambda w: w['position'])
        result = {"label": fallback['text'], "position": fallback['position']}
    except Exception as e:
        return jsonify({"error": f"OpenAI API error: {str(e)}"}), 500

    return jsonify(result), 200