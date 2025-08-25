import re
import matplotlib.pyplot as plt
import streamlit as st
from transformers import pipeline
from wordcloud import WordCloud
import google.generativeai as genai
import os

sentiment_pipeline = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")

genai.configure(api_key='AIzaSyB6rxSgNbcd8mhXq-aggxRje-_UYRy8CDM')

generation_config = {
  "temperature": 0.5,
  "top_p": 0.95,
  "top_k": 64,
  "max_output_tokens": 8192,
  "response_mime_type": "text/plain",
}

safety_settings = [
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
]


model = genai.GenerativeModel(
  model_name="gemini-1.5-flash",
  safety_settings=safety_settings,
  generation_config=generation_config,
)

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

def get_sentiment_emoji(sentiment):
    if sentiment == "POSITIVE":
        return "\U0001F60A"  
    elif sentiment == "NEGATIVE":
        return "\U0001F622" 
    elif sentiment == "NEUTRAL":
        return "\U0001F610" 

def sentiment_analysis(text):
    result = sentiment_pipeline(text)[0]
    star_rating = int(result['label'].split()[0])
    sentiment = map_star_to_sentiment(star_rating)
    sentiment_score = result['score']
    return sentiment, sentiment_score

def visualize_results(sentiment, sentiment_score):
    labels = [sentiment]
    values = [sentiment_score]
    colors = ['blue'] if sentiment == "POSITIVE" else ['red'] if sentiment == "NEGATIVE" else ['gray']
    fig, ax = plt.subplots()
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Confidence')
    ax.set_title('Sentiment Analysis Results')
    st.pyplot(fig)

def generate_wordcloud(text):
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots()
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)

st.title("AI Powered Chatbot For Sentiment Analysis ")
user_input = st.text_area("You:", "")
if st.button("Send"):
    if user_input:
     
        processed_text = preprocess_text(user_input)
        
     
        sentiment, sentiment_score = sentiment_analysis(processed_text)
        sentiment_emoji = get_sentiment_emoji(sentiment)
        
        st.write(f"**Sentiment:** {sentiment} {sentiment_emoji}")
        st.write(f"**Confidence:** {sentiment_score * 100:.2f}%")
        
       
        visualize_results(sentiment, sentiment_score)
        
    
        st.write("### Word Cloud")
        generate_wordcloud(processed_text)
        
      
        chat_session = model.start_chat(
            history=[
                {
                    "role": "user",
                    "parts": [user_input],
                }
            ]
        )
        
        response = chat_session.send_message(user_input)
        st.write(response.text)
