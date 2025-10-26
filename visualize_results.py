import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

INPUT_FILE = "notfall_reviews_transformed.json"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    segments = json.load(f)

df = pd.DataFrame(segments)

# Sentiment in Zahlenwert
sentiment_map = {"positive": 1, "neutral": 0, "negative": -1}
df["sentiment_score"] = df["sentiment"].map(sentiment_map)

# Bereichsspalte absichern, falls es mehrere Labels gibt
df["bereich"] = df["bereich"].apply(lambda x: x[0] if isinstance(x, list) and x else "allgemein")

# PLOT 1: Anzahl Segmente pro Bereich
bereich_counts = df["bereich"].value_counts()
plt.figure(figsize=(8, 6))
sns.barplot(x=bereich_counts.index, y=bereich_counts.values, hue=bereich_counts.index,
            legend=False, palette="Blues_r")
plt.title("Anzahl Segmente pro Bereich")
plt.ylabel("Anzahl Segmente")
plt.xlabel("Bereich")
plt.xticks(rotation=30)
for i, count in enumerate(bereich_counts.values):
    plt.text(i, count + 0.05*max(bereich_counts.values), str(count), 
             ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# PLOT 2: Durchschnittliches Sentiment pro Bereich
bereich_sentiment = df.groupby("bereich")["sentiment_score"].mean()
gesamt_avg_sentiment = df["sentiment_score"].mean()

plt.figure(figsize=(8, 6))
sns.barplot(x=bereich_sentiment.index, y=bereich_sentiment.values, hue=bereich_sentiment.index,
            legend=False, palette="coolwarm")
plt.axhline(gesamt_avg_sentiment, color='gray', linestyle='--',
            label=f"Durchschnitt Gesamt ({gesamt_avg_sentiment:.2f})")
plt.title("Durchschnittliches Sentiment pro Bereich")
plt.ylabel("Durchschnittliches Sentiment")
plt.xlabel("Bereich")
plt.legend()
plt.xticks(rotation=30)
for i, score in enumerate(bereich_sentiment.values):
    plt.text(i, score + 0.01, f"{score:.2f}", 
             ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# TOP 20 Themen Insgesammt
all_topics = []
for idx, row in df.iterrows():
    if isinstance(row["bert_topics"], list):
        all_topics.extend([(topic, row["sentiment_score"]) for topic in row["bert_topics"]])

topic_counter = Counter([t[0] for t in all_topics])
topic_sentiment = {}
for topic, sentiment in all_topics:
    if topic not in topic_sentiment:
        topic_sentiment[topic] = []
    topic_sentiment[topic].append(sentiment)

top20_topics = []
for topic, count in topic_counter.most_common(20):
    avg_sent = round(sum(topic_sentiment[topic]) / len(topic_sentiment[topic]), 2)
    top20_topics.append((topic, count, avg_sent))

top20_df = pd.DataFrame(top20_topics, columns=["Thema", "Anzahl", "Durchschnittliches Sentiment"])
print("\nTop 20 Themen insgesamt")
print(top20_df.to_string(index=False))

# Top 8 Themen pro Bereich
print("\nTop 8 Themen pro Bereich")
for bereich, group in df.groupby("bereich"):
    group_topics = []
    for idx, row in group.iterrows():
        if isinstance(row["bert_topics"], list):
            group_topics.extend([(topic, row["sentiment_score"]) for topic in row["bert_topics"]])
    
    group_counter = Counter([t[0] for t in group_topics])
    group_sentiment = {}
    for topic, sentiment in group_topics:
        if topic not in group_sentiment:
            group_sentiment[topic] = []
        group_sentiment[topic].append(sentiment)
    
    top8 = []
    for topic, count in group_counter.most_common(8):
        avg_sent = round(sum(group_sentiment[topic]) / len(group_sentiment[topic]), 2)
        top8.append((topic, count, avg_sent))
    
    top8_df = pd.DataFrame(top8, columns=["Thema", "Anzahl", "Durchschnittliches Sentiment"])
    print(f"\n--- Bereich: {bereich} ---")
    print(top8_df.to_string(index=False))
