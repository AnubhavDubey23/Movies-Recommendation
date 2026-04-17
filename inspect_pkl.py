import pickle
import pandas as pd

print("Loading pickle...")
with open('movies_dict.pkl', 'rb') as f:
    d = pickle.load(f)

print("Keys:", list(d.keys()))
df = pd.DataFrame(d)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First 2 rows:")
print(df.head(2).to_string())
