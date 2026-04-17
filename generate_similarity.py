"""Generate the missing similarity.pkl from movies_dict.pkl (fast version)"""
import pickle
import pandas as pd
import time
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

t0 = time.time()
print("Loading movies_dict.pkl...")
with open('movies_dict.pkl', 'rb') as f:
    movies_dict = pickle.load(f)

df = pd.DataFrame(movies_dict)
print(f"Loaded {len(df)} movies ({time.time()-t0:.1f}s)")

print("Vectorizing tags (sparse)...")
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(df['tags'])  # Keep sparse! Don't call .toarray()
print(f"Vectors shape: {vectors.shape} ({time.time()-t0:.1f}s)")

print("Computing cosine similarity (sparse input)...")
sim = cosine_similarity(vectors)  # Pass sparse matrix directly
print(f"Similarity matrix shape: {sim.shape} ({time.time()-t0:.1f}s)")

print("Saving similarity.pkl...")
with open('similarity.pkl', 'wb') as f:
    pickle.dump(sim, f)

print(f"Done! similarity.pkl created successfully in {time.time()-t0:.1f}s")
