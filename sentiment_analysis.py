import re
import matplotlib.pyplot as plt
import streamlit as st
from transformers import pipeline


sentiment_pipeline = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")

def preprocess_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def map_star_to_sentiment(star_rating):
    if star_rating in [1, 2]:
        return "NEGATIVE"
    elif star_rating == 3:
        return "NEUTRAL"
    elif star_rating in [4, 5]:
        return "POSITIVE"

def sentiment_analysis(text):
    result = sentiment_pipeline(text)[0]
    star_rating = int(result['label'].split()[0])
    sentiment = map_star_to_sentiment(star_rating)
    sentiment_score = result['score']
    return sentiment, sentiment_score
