# transform.py
from prefect import flow, task
import os
import json
import spacy
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from transformers import pipeline
import nltk
from nltk.corpus import stopwords

nlp = spacy.load("de_core_news_sm")
sentiment_analyzer = pipeline("sentiment-analysis", model="oliverguhr/german-sentiment-bert")
bert_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

nltk.download('stopwords')
german_stopwords = stopwords.words('german')

INPUT_FILE = "notfall_reviews_raw.json"
OUTPUT_FILE = "notfall_reviews_transformed.json"

# Bereichs Wörter zum Zuordnen
BEREICHE = {
    "Rettungsdienst": ["rettungsdienst","krankenwagen","notarzt","sanitäter","rtw"],
    "Notaufnahme": ["notaufnahme","krankenhaus","aufnahme","station","schockraum","reanimationsraum"],
    "Bereitschaftsdienst": ["ärztlicher bereitschaftsdienst","notdienst","116117","hausarzt","praxis"]
}

# Bestimmt den Bereich der notfallmedizinischen Versorgung
def assign_Bereiche(text, place_name=None):
    text_lower = text.lower()
    bereiche = []

    for bereich, keywords in BEREICHE.items():
        if any(kw in text_lower for kw in keywords):
            bereiche.append(bereich)
    if not bereiche and place_name:
        place_lower = place_name.lower()
        for bereich, keywords in BEREICHE.items():
            if any(kw in place_lower for kw in keywords):
                bereiche.append(bereich)
    if not bereiche:
        bereiche = ["allgemein"]

    return bereiche

# Diese Funktion teilt die Review in Segmente und bestimmt Stimmung mit BERT und speichert das Segment ab
def segment_review(review):
    doc = nlp(review["review_text"])
    segments = []
    for sent in doc.sents:
        sent_text = sent.text.strip()
        if not sent_text:
            continue
        sentiment = sentiment_analyzer(sent_text)[0]["label"].lower()
        bereich = assign_Bereiche(sent_text, place_name=review["place_name"])
        segments.append({
            "original_review_id": review["review_id"],
            "place_id": review["place_id"],
            "place_name": review["place_name"],
            "place_address": review["place_address"],
            "segment_text": sent_text,
            "bereich": bereich,
            "sentiment": sentiment,
            "rating": review["rating"],
            "review_time": review["review_time"]
        })
    return segments

# Funktion zur Bestimmung der Themen mit BERTopic und somit der angesprochenen Qualitätskriterien des Segments
def extract_bert_topics(segments):
    texts = [s["segment_text"] for s in segments]
    if not texts:
        return segments

    topic_model = BERTopic(
        embedding_model=bert_model,
        language="multilingual",
        vectorizer_model=CountVectorizer(stop_words=german_stopwords)
    )

    topics, probs = topic_model.fit_transform(texts)

    topic_info = topic_model.get_topic_info()
    topic_keywords = {}
    for idx, row in topic_info.iterrows():
        if row["Topic"] == -1: 
            continue
        keywords = [word for word, _ in topic_model.get_topic(row["Topic"])]
        topic_keywords[row["Topic"]] = keywords

    for i, seg in enumerate(segments):
        seg["bert_topics"] = topic_keywords.get(topics[i], ["unbekannt"])

    return segments

# Prefect Task
@task
def transform_reviews():
    if not os.path.exists(INPUT_FILE):
        print(f" Input Fehler")
        return []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        reviews = json.load(f)

    segmente = []
    for review in reviews:
        segmente.extend(segment_review(review))

    segmente = extract_bert_topics(segmente)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(segmente, f, ensure_ascii=False, indent=2)

    return segmente


# PREFECT FLOW
@flow
def transform_pipeline():
    transform_reviews()

if __name__ == "__main__":
    transform_pipeline()