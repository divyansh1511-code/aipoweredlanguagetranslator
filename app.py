from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pymongo import MongoClient
import torch
import datetime

app = Flask(__name__)

# -------------------------
# MongoDB Setup
# -------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["translatorDB"]
collection = db["translations"]

# -------------------------
# Load Multi-Language Model (NLLB-200)
# -------------------------
model_name = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# -------------------------
# Extended Language Code Mapping (35+ languages)
# -------------------------
language_codes = {
    # Common
    "English":            "eng_Latn",

    # Asian Languages
    "Hindi":              "hin_Deva",
    "Bengali":            "ben_Beng",
    "Tamil":              "tam_Taml",
    "Telugu":             "tel_Telu",
    "Marathi":            "mar_Deva",
    "Urdu":               "urd_Arab",
    "Japanese":           "jpn_Jpan",
    "Chinese Simplified": "zho_Hans",
    "Chinese Traditional":"zho_Hant",
    "Korean":             "kor_Hang",
    "Thai":               "tha_Thai",
    "Vietnamese":         "vie_Latn",
    "Indonesian":         "ind_Latn",
    "Malay":              "zsm_Latn",

    # European Languages
    "French":             "fra_Latn",
    "German":             "deu_Latn",
    "Spanish":            "spa_Latn",
    "Italian":            "ita_Latn",
    "Portuguese":         "por_Latn",
    "Dutch":              "nld_Latn",
    "Polish":             "pol_Latn",
    "Russian":            "rus_Cyrl",
    "Ukrainian":          "ukr_Cyrl",
    "Swedish":            "swe_Latn",
    "Norwegian":          "nob_Latn",
    "Danish":             "dan_Latn",
    "Finnish":            "fin_Latn",
    "Greek":              "ell_Grek",
    "Czech":              "ces_Latn",
    "Romanian":           "ron_Latn",
    "Hungarian":          "hun_Latn",
    "Turkish":            "tur_Latn",

    # Middle East & Africa
    "Arabic":             "arb_Arab",
    "Persian":            "pes_Arab",
    "Hebrew":             "heb_Hebr",
    "Swahili":            "swh_Latn",
    "Amharic":            "amh_Ethi",
}

# -------------------------
# Routes
# -------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    translated_text = ""

    if request.method == "POST":
        input_text = request.form.get("text", "").strip()
        target_lang = request.form.get("language", "French")

        if not input_text:
            return render_template("index.html", output="", error="Please enter some text to translate.")

        if target_lang not in language_codes:
            return render_template("index.html", output="", error=f"Language '{target_lang}' is not supported.")

        target_code = language_codes[target_lang]

        # Tokenize input
        inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True, max_length=512)

        # Generate translation
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_code),
            max_length=400,
            num_beams=4,
            early_stopping=True
        )

        # Decode output
        translated_text = tokenizer.batch_decode(
            translated_tokens,
            skip_special_tokens=True
        )[0]

        # Save to MongoDB
        collection.insert_one({
            "input": input_text,
            "target_language": target_lang,
            "target_code": target_code,
            "output": translated_text,
            "timestamp": datetime.datetime.utcnow()
        })

    # Fetch last 20 translations from MongoDB (newest first)
    # Sort by _id descending so old records without timestamp also show
    history = list(collection.find().sort("_id", -1).limit(20))
    for h in history:
        h["_id"] = str(h["_id"])
        if "timestamp" in h:
            h["timestamp"] = h["timestamp"].strftime("%d %b %Y, %I:%M %p")
        else:
            h["timestamp"] = "No date"

    return render_template("index.html", output=translated_text, history=history)


@app.route("/delete/<id>", methods=["POST"])
def delete_history(id):
    from bson import ObjectId
    from flask import redirect, url_for
    collection.delete_one({"_id": ObjectId(id)})
    return redirect(url_for("index"))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    from flask import redirect, url_for
    collection.delete_many({})
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)