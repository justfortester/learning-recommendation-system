import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print("✅ AI Environment Ready!")
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)

# Test simple recommendation logic
print("\n🎯 Testing recommendation logic...")
# Simulate content-based filtering
content_features = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
user_profile = np.array([1, 0, 1])
similarity = cosine_similarity([user_profile], content_features)
print("Content similarity scores:", similarity[0])
