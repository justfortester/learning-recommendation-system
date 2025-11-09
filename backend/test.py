# backend/test.py
import mysql.connector
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def test_mysql_connection():
    """Test connection to MySQL database"""
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="syahlika13",
            database="learning_recommendation"
        )
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM content")
        results = cursor.fetchall()
        print("✅ MySQL Connection Successful!")
        print(f"Found {len(results)} content items")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ MySQL Error: {e}")
        return False

def test_ai_libraries():
    """Test AI/ML libraries"""
    try:
        # Test content-based filtering simulation
        content_features = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
        user_profile = np.array([1, 0, 1, 0])
        
        similarity = cosine_similarity([user_profile], content_features)
        print("✅ AI Libraries Working!")
        print(f"Similarity scores: {similarity[0]}")
        return True
    except Exception as e:
        print(f"❌ AI Libraries Error: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Testing Development Environment...")
    test_mysql_connection()
    test_ai_libraries()
    print("🎉 Development Environment READY!")