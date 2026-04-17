import os
from dotenv import load_dotenv
import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

OMDB_API_KEY = os.environ.get('OMDB_API_KEY', 'c96c89de')

PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750?text=No+Poster"

@st.cache_data
def load_data():
    """Load movies and compute similarity matrix (cached)."""
    movies_dict = pickle.load(open('movies_dict.pkl', 'rb'))
    movies_df = pd.DataFrame(movies_dict)

    # Remove duplicate titles to avoid ambiguity
    movies_df = movies_df.drop_duplicates(subset='title', keep='first').reset_index(drop=True)

    # Compute similarity on the fly (with caching so it only runs once)
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies_df['tags'])  # sparse matrix
    sim = cosine_similarity(vectors)

    return movies_df, sim

def fetch_poster(movie_title):
    """Fetch movie poster using OMDb API (searches by title)."""
    url = "https://www.omdbapi.com/?t={}&apikey={}".format(
        requests.utils.quote(movie_title), OMDB_API_KEY
    )
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        poster = data.get('Poster', 'N/A')
        if poster and poster != 'N/A':
            return poster
    except Exception:
        pass
    return PLACEHOLDER_POSTER

def recommend(movie, movies, similarity):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1: 7]

    recommended_movies_names = []
    recommended_movies_poster = []

    for i in movie_list:
        title = movies.iloc[i[0]].title
        recommended_movies_names.append(title)
        recommended_movies_poster.append(fetch_poster(title))

    return recommended_movies_names, recommended_movies_poster

# Load data
movies, similarity = load_data()

st.header('Movie Recommender System')
movies_list = movies['title'].values
selected_movie_name = st.selectbox('Type or Select a Movie from dropdown Menu', movies_list)

if st.button('Show Recommendation'):
    recommended_movie_names, recommended_movie_posters = recommend(selected_movie_name, movies, similarity)

    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    with col1:
        st.text(recommended_movie_names[0])
        st.image(recommended_movie_posters[0], width=190)
    with col2:
        st.text(recommended_movie_names[1])
        st.image(recommended_movie_posters[1], width=190)
    with col3:
        st.text(recommended_movie_names[2])
        st.image(recommended_movie_posters[2], width=190)
    with col4:
        st.text(recommended_movie_names[3])
        st.image(recommended_movie_posters[3], width=190)
    with col5:
        st.text(recommended_movie_names[4])
        st.image(recommended_movie_posters[4], width=190)
    with col6:
        st.text(recommended_movie_names[5])
        st.image(recommended_movie_posters[5], width=190)
