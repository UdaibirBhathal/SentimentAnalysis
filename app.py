
"""
Mental Health Data Analysis Web App using Streamlit

Instructions:
-------------
1. Ensure that 'app.py' and 'mental_health.csv' are in the same folder.
2. Open terminal/command prompt and navigate to the folder.
3. Run the following command:
      streamlit run app.py
4. The default CSV file 'mental_health.csv' will be loaded automatically.

Note:
-----
You must have Python and Streamlit installed.
Install using:
      pip install streamlit pandas matplotlib seaborn textblob wordcloud nltk
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from wordcloud import WordCloud
import re
import os
from collections import Counter
import nltk

# Download NLTK resources
nltk.download('punkt')

# Set up Streamlit page
st.set_page_config(page_title="Mental Health Dashboard", layout="wide")
st.title("🧠 Mental Health Sentiment Dashboard (Reddit Dataset)")

# Load default CSV
default_csv = "mental_health.csv"

if not os.path.exists(default_csv):
    st.error("⚠️ File 'mental_health.csv' not found in the same directory!")
    st.stop()

try:
    df = pd.read_csv(default_csv, on_bad_lines='skip', encoding='utf-8')
    st.success("✅ Default dataset loaded.")
except Exception as e:
    st.error(f"❌ Failed to load dataset: {e}")
    st.stop()

# Define helper functions
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

def classify(score):
    if score > 0.1:
        return 'Positive'
    elif score < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

def emoji_label(label):
    return {
        'Positive': '😊 Positive',
        'Neutral': '😐 Neutral',
        'Negative': '😞 Negative'
    }.get(label, label)

# Display raw data
st.subheader("📄 Raw Dataset")
st.dataframe(df)

st.subheader("📊 Basic Statistics")
st.write(df.describe())

# Clean and Analyze Text
df['cleaned_text'] = df['selftext'].apply(clean_text)
df['sentiment_score'] = df['cleaned_text'].apply(lambda x: TextBlob(x).sentiment.polarity)
df['sentiment_label'] = df['sentiment_score'].apply(classify)
df['sentiment_with_emoji'] = df['sentiment_label'].apply(emoji_label)

# Sentiment Distribution Chart
st.subheader("💬 Sentiment Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x='sentiment_label', data=df, order=['Positive', 'Neutral', 'Negative'], palette='Set2', ax=ax1)
st.pyplot(fig1)

# Word Cloud
st.subheader("☁️ Word Cloud of All Posts")
all_text = " ".join(df['cleaned_text'].dropna())
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
fig2, ax2 = plt.subplots()
ax2.imshow(wordcloud, interpolation='bilinear')
ax2.axis('off')
st.pyplot(fig2)

# Most Common Words
st.subheader("🗂 Most Common Words")
all_words = " ".join(df['cleaned_text'].dropna()).split()
most_common = Counter(all_words).most_common(10)
common_words_df = pd.DataFrame(most_common, columns=["Word", "Frequency"])
st.bar_chart(common_words_df.set_index("Word"))

# Top Positive and Negative Posts
st.subheader("😊 Most Positive Post")
st.write(df.loc[df['sentiment_score'].idxmax()][['selftext', 'sentiment_score']])

st.subheader("😞 Most Negative Post")
st.write(df.loc[df['sentiment_score'].idxmin()][['selftext', 'sentiment_score']])

# Keyword Search
st.subheader("🔍 Search Posts by Keyword")
keyword = st.text_input("Enter a keyword (e.g., anxiety, therapy, panic):")
if keyword:
    filtered = df[df['cleaned_text'].str.contains(rf'\b{keyword.lower()}\b', na=False)]
    st.write(f"Found {len(filtered)} posts with '{keyword}':")
    st.dataframe(filtered[['selftext', 'sentiment_with_emoji']])

# Filter by Sentiment
st.subheader("🔎 Filter Posts by Sentiment")
selected_sentiment = st.selectbox("Choose Sentiment", ["Positive", "Neutral", "Negative"])
filtered_sentiment_df = df[df['sentiment_label'] == selected_sentiment]
st.dataframe(filtered_sentiment_df[['selftext', 'sentiment_score']])

# Download Processed Data
st.subheader("📥 Download Processed CSV")
st.download_button("Download", data=df.to_csv(index=False), file_name="sentiment_analysis_output.csv", mime='text/csv')
