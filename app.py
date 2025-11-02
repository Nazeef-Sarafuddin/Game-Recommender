import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np

# --- LOAD DATASET ---
df = pd.read_csv("cleaned_pc_games_dataset.csv")

# --- CLEAN DATA ---
df = df.drop_duplicates(subset="Name")
df = df.dropna(subset=["Name", "Summary"])
df["Genres"] = df["Genres"].fillna("Unknown")
df["Rating"] = df["Rating"].fillna(0)

# --- VECTORIZE TEXT FEATURES ---
tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
tfidf_matrix = tfidf.fit_transform(df["Genres"] + " " + df["Summary"])

# --- SIMILARITY MATRIX ---
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# --- NORMALIZE RATINGS ---
scaler = MinMaxScaler()
df["Rating_Scaled"] = scaler.fit_transform(df[["Rating"]])

# --- RECOMMENDER FUNCTION ---
def recommend_games_weighted(game_name, top_n=10, alpha=0.8):
    if game_name not in df["Name"].values:
        return pd.DataFrame()

    idx = df[df["Name"] == game_name].index[0]
    sim_scores = list(enumerate(similarity_matrix[idx]))

    combined_scores = []
    for i, sim in sim_scores:
        rating_sim = df.iloc[i]["Rating_Scaled"]
        combined = (alpha * sim) + ((1 - alpha) * rating_sim)
        combined_scores.append((i, combined))

    combined_scores = sorted(combined_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]

    recs = []
    for i, score in combined_scores:
        recs.append({
            "Name": df.iloc[i]["Name"],
            "Rating": df.iloc[i]["Rating"],
            "Genres": df.iloc[i]["Genres"],
            "Summary": df.iloc[i]["Summary"][:200] + "...",
            "Score": round(score, 3)
        })
    return pd.DataFrame(recs)

# --- STREAMLIT UI ---
st.set_page_config(page_title="🎮 Game Recommender", page_icon="🎮", layout="wide")
st.title("🎮 AI Game Recommender System")
st.markdown("Find games similar to your favorites — powered by ML and TF-IDF similarity.")

# Select Game
game_name = st.selectbox("Choose a game:", df["Name"].sort_values())

alpha = st.slider("Content vs Rating Weight (α)", 0.0, 1.0, 0.8, 0.1)
top_n = st.slider("Number of Recommendations", 5, 20, 10)

if st.button("🔍 Get Recommendations"):
    recs = recommend_games_weighted(game_name, top_n=top_n, alpha=alpha)
    if recs.empty:
        st.warning("No recommendations found.")
    else:
        st.success(f"Games similar to **{game_name}**:")
        st.dataframe(recs, use_container_width=True)
