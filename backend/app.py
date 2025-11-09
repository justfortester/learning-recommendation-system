from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import mysql.connector
from typing import List, Dict, Any, Optional
from typing import List, Dict, Any
import os
import sys

# Add project root to Python path for correct imports
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

print("🚀 Initializing Learning Recommendation System...")

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Syahlika13!',
    'database': 'learning_recommendation'
}

class LearningRecommendationEngine:
    """
    Content-Based Filtering Recommendation Engine
    for Personalized Learning Content Recommendations
    """
    
    def __init__(self):
        self.content_df = None
        self.user_profiles = {}
        self.learning_style_encoder = LabelEncoder()
        self.content_type_encoder = LabelEncoder()
        self.difficulty_encoder = LabelEncoder()
        
        # Learning style feature weights
        self.style_weights = {
            'visual': 0.3,
            'auditory': 0.3, 
            'reading': 0.2,
            'kinesthetic': 0.2
        }
        
        self.db_config = DB_CONFIG
        print("✅ Recommendation Engine initialized")
    
    def connect_database(self):
        """Connect to MySQL database"""
        try:
            conn = mysql.connector.connect(**self.db_config)
            return conn
        except Exception as e:
            print(f"❌ Database connection error: {e}")
            return None
    
    def load_content_data(self):
        """Load learning content from database or create sample data"""
        conn = self.connect_database()
        if conn:
            try:
                query = "SELECT * FROM content"
                self.content_df = pd.read_sql(query, conn)
                print(f"✅ Loaded {len(self.content_df)} content items from database")
                self._preprocess_content_data()
            except Exception as e:
                print(f"❌ Error loading from database: {e}")
                self._create_sample_data()
            finally:
                conn.close()
        else:
            self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample content data for testing"""
        sample_data = {
            'id': range(1, 16),
            'title': [
                'Python Variables Video Tutorial',
                'Functions Explained Article',
                'Hands-on Coding Exercise',
                'OOP Concepts Visualization',
                'Debugging Techniques Podcast',
                'Data Structures Practice',
                'Algorithm Visualization',
                'Web Development Guide',
                'Database Design Tutorial',
                'Project Building Workshop',
                'CSS Styling Visual Guide',
                'JavaScript Audio Tutorial',
                'API Development Reading',
                'Mobile App Kinesthetic Lab',
                'Git Version Control Practice'
            ],
            'content_type': ['video', 'article', 'exercise', 'video', 'audio', 
                           'exercise', 'video', 'article', 'video', 'exercise',
                           'video', 'audio', 'article', 'exercise', 'exercise'],
            'learning_style': ['visual', 'reading', 'kinesthetic', 'visual', 'auditory', 
                             'kinesthetic', 'visual', 'reading', 'visual', 'kinesthetic',
                             'visual', 'auditory', 'reading', 'kinesthetic', 'kinesthetic'],
            'difficulty_level': ['beginner', 'beginner', 'intermediate', 'intermediate', 'beginner', 
                               'advanced', 'intermediate', 'beginner', 'advanced', 'advanced',
                               'beginner', 'intermediate', 'intermediate', 'advanced', 'intermediate'],
            'description': [
                'Learn Python variables with visual examples',
                'Detailed explanation of functions in programming',
                'Practice coding with hands-on exercises',
                'Visual guide to Object-Oriented Programming',
                'Audio tutorial for debugging techniques',
                'Advanced data structures practice',
                'Visual representation of algorithms',
                'Comprehensive web development guide',
                'Database design concepts tutorial',
                'Build real projects workshop',
                'CSS styling with visual examples',
                'JavaScript concepts through audio',
                'API development reading materials',
                'Mobile app development hands-on lab',
                'Git practice exercises'
            ]
        }
        
        self.content_df = pd.DataFrame(sample_data)
        self._preprocess_content_data()
        print("✅ Created sample content data for testing")
    
    def _preprocess_content_data(self):
        """Preprocess content data for recommendation"""
        if self.content_df is not None:
            # Encode categorical features
            self.content_df['learning_style_encoded'] = self.learning_style_encoder.fit_transform(
                self.content_df['learning_style']
            )
            self.content_df['content_type_encoded'] = self.content_type_encoder.fit_transform(
                self.content_df['content_type']
            )
            self.content_df['difficulty_encoded'] = self.difficulty_encoder.fit_transform(
                self.content_df['difficulty_level']
            )
            
            # Create feature vectors
            self.content_df['feature_vector'] = self.content_df.apply(
                self._create_content_feature_vector, axis=1
            )
    
    def _create_content_feature_vector(self, row) -> np.ndarray:
        """Create feature vector for a content item"""
        # One-hot encoding for learning style
        style_vector = np.zeros(4)  # 4 learning styles
        style_index = ['visual', 'auditory', 'reading', 'kinesthetic'].index(row['learning_style'])
        style_vector[style_index] = self.style_weights[row['learning_style']]
        
        # Other features (content type, difficulty)
        other_features = np.array([
            row['content_type_encoded'] / 4.0,  # Normalize (4 content types)
            row['difficulty_encoded'] / 2.0     # Normalize (3 difficulty levels)
        ])
        
        return np.concatenate([style_vector, other_features])
    
    def create_user_profile(self, user_id: str, learning_style: str, preferred_difficulty: str = 'beginner'):
        """Create or update user profile"""
        # Create user feature vector based on preferences
        style_vector = np.zeros(4)
        style_index = ['visual', 'auditory', 'reading', 'kinesthetic'].index(learning_style)
        style_vector[style_index] = 1.0  # Strong preference for user's style
        
        # Difficulty preference
        difficulty_mapping = {'beginner': 0, 'intermediate': 0.5, 'advanced': 1.0}
        difficulty_pref = difficulty_mapping.get(preferred_difficulty, 0)
        
        # Content type preference (neutral for now)
        content_type_pref = 0.5
        
        user_vector = np.concatenate([
            style_vector,
            np.array([content_type_pref, difficulty_pref])
        ])
        
        self.user_profiles[user_id] = {
            'vector': user_vector,
            'learning_style': learning_style,
            'preferred_difficulty': preferred_difficulty
        }
        print(f"✅ Created profile for user {user_id} with learning style: {learning_style}")
    
    def get_recommendations(self, user_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Get personalized recommendations for user"""
        if user_id not in self.user_profiles:
            raise ValueError(f"User {user_id} profile not found. Please create user profile first.")
        
        if self.content_df is None:
            self.load_content_data()
        
        user_vector = self.user_profiles[user_id]['vector']
        
        # Calculate similarity scores
        similarity_scores = []
        for idx, row in self.content_df.iterrows():
            content_vector = row['feature_vector']
            similarity = cosine_similarity([user_vector], [content_vector])[0][0]
            similarity_scores.append(similarity)
        
        # Add similarity scores to dataframe
        self.content_df['similarity_score'] = similarity_scores
        
        # Get top N recommendations
        recommendations = self.content_df.nlargest(top_n, 'similarity_score')
        
        # Format results
        result = []
        for _, row in recommendations.iterrows():
            user_style = self.user_profiles[user_id]['learning_style']
            match_level = "Perfect" if row['learning_style'] == user_style else "Good"
            
            result.append({
                'content_id': int(row['id']),
                'title': row['title'],
                'description': row.get('description', 'No description available'),
                'content_type': row['content_type'],
                'learning_style': row['learning_style'],
                'difficulty_level': row['difficulty_level'],
                'similarity_score': round(row['similarity_score'], 3),
                'match_level': match_level,
                'reason': f"{match_level} match for your {user_style} learning style"
            })
        
        return result
    
    def explain_recommendation(self, user_id: str, content_id: int) -> str:
        """Explain why a content was recommended to user"""
        if user_id not in self.user_profiles:
            return "User profile not found"
        
        content_row = self.content_df[self.content_df['id'] == content_id].iloc[0]
        user_style = self.user_profiles[user_id]['learning_style']
        user_difficulty = self.user_profiles[user_id]['preferred_difficulty']
        
        explanation = f"""
🎯 **Recommendation Explanation**

📚 **Content:** {content_row['title']}
🎨 **Your Learning Style:** {user_style}
📖 **Content Learning Style:** {content_row['learning_style']}
⭐ **Style Match:** {'Perfect! 🎉' if content_row['learning_style'] == user_style else 'Good match 👍'}
📊 **Content Type:** {content_row['content_type'].title()}
⚡ **Difficulty:** {content_row['difficulty_level'].title()} 
🎯 **Your Preferred Difficulty:** {user_difficulty.title()}
📈 **Similarity Score:** {content_row['similarity_score']:.3f}

💡 **Why this was recommended:**
This content aligns with your {user_style} learning preference 
and provides {content_row['difficulty_level']} level material that matches your current level.
"""
        
        return explanation

class UserModel:
    """User model for handling user data"""
    
    def __init__(self, db_config: Dict[str, Any]):
        self.db_config = db_config
        self._ensure_tables_exist()
    
    def connect(self):
        """Create database connection"""
        try:
            return mysql.connector.connect(**self.db_config)
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            return None
    
    def _ensure_tables_exist(self):
        """Ensure required tables exist"""
        conn = self.connect()
        if not conn:
            print("⚠️  Could not connect to database, using in-memory storage")
            return
        
        cursor = conn.cursor()
        try:
            # Create users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    email VARCHAR(100),
                    learning_style ENUM('visual', 'auditory', 'reading', 'kinesthetic'),
                    preferred_difficulty ENUM('beginner', 'intermediate', 'advanced') DEFAULT 'beginner',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create content table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS content (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    description TEXT,
                    content_type ENUM('video', 'article', 'exercise', 'audio'),
                    learning_style ENUM('visual', 'auditory', 'reading', 'kinesthetic'),
                    difficulty_level ENUM('beginner', 'intermediate', 'advanced'),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()
            print("✅ Database tables ensured")
        except Exception as e:
            print(f"❌ Error creating tables: {e}")
        finally:
            cursor.close()
            conn.close()
    
    def create_user(self, username: str, email: str, learning_style: str, preferred_difficulty: str = 'beginner') -> Optional[int]:
        """Create new user and return user ID"""
        conn = self.connect()
        if not conn:
            # Fallback: return mock user ID
            return 1
        
        cursor = conn.cursor()
        try:
            query = """
            INSERT INTO users (username, email, learning_style, preferred_difficulty) 
            VALUES (%s, %s, %s, %s)
            """
            cursor.execute(query, (username, email, learning_style, preferred_difficulty))
            conn.commit()
            user_id = cursor.lastrowid
            print(f"✅ User {username} created with ID: {user_id}")
            return user_id
        except mysql.connector.Error as e:
            print(f"❌ Error creating user: {e}")
            return None
        finally:
            cursor.close()
            conn.close()
    
    def get_user(self, user_id: int):
        """Get user by ID"""
        conn = self.connect()
        if not conn:
            return None
        
        cursor = conn.cursor(dictionary=True)
        try:
            query = "SELECT * FROM users WHERE id = %s"
            cursor.execute(query, (user_id,))
            return cursor.fetchone()
        except mysql.connector.Error as e:
            print(f"❌ Error getting user: {e}")
            return None
        finally:
            cursor.close()
            conn.close()

class ContentModel:
    """Content model for handling learning materials"""
    
    def __init__(self, db_config: Dict[str, Any]):
        self.db_config = db_config
    
    def connect(self):
        """Create database connection"""
        try:
            return mysql.connector.connect(**self.db_config)
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            return None
    
    def get_all_content(self):
        """Get all learning content"""
        conn = self.connect()
        if not conn:
            return []
        
        cursor = conn.cursor(dictionary=True)
        try:
            query = "SELECT * FROM content ORDER BY id"
            cursor.execute(query)
            return cursor.fetchall()
        except mysql.connector.Error as e:
            print(f"❌ Error getting content: {e}")
            return []
        finally:
            cursor.close()
            conn.close()
    
    def get_content_by_style(self, learning_style: str):
        """Get content by specific learning style"""
        conn = self.connect()
        if not conn:
            return []
        
        cursor = conn.cursor(dictionary=True)
        try:
            query = "SELECT * FROM content WHERE learning_style = %s"
            cursor.execute(query, (learning_style,))
            return cursor.fetchall()
        except mysql.connector.Error as e:
            print(f"❌ Error getting content by style: {e}")
            return []
        finally:
            cursor.close()
            conn.close()

# Initialize models and engine
user_model = UserModel(DB_CONFIG)
content_model = ContentModel(DB_CONFIG)
recommendation_engine = LearningRecommendationEngine()

# Load initial data
recommendation_engine.load_content_data()

# ==================== FLASK ROUTES ====================

@app.route('/')
def home():
    """Home page with API information"""
    return jsonify({
        "message": "🎓 Learning Recommendation System API",
        "version": "2.0",
        "status": "running",
        "endpoints": {
            "POST /api/users": "Create user profile",
            "GET /api/users?user_id=<id>": "Get user info",
            "GET /api/content": "Get all learning content",
            "GET /api/content?learning_style=<style>": "Get content by learning style",
            "GET /api/recommend/<user_id>": "Get personalized recommendations",
            "GET /api/recommend/explain/<user_id>/<content_id>": "Get recommendation explanation",
            "GET /api/learning-styles": "Get available learning styles",
            "GET /api/health": "System health check"
        }
    })

@app.route('/api/users', methods=['GET', 'POST'])
def users():
    """User management endpoints"""
    if request.method == 'GET':
        user_id = request.args.get('user_id')
        if user_id:
            user = user_model.get_user(int(user_id))
            return jsonify(user) if user else jsonify({"error": "User not found"}), 404
        else:
            return jsonify({"message": "Provide user_id parameter to get user info"})
    
    elif request.method == 'POST':
        data = request.json
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        required_fields = ['username', 'email', 'learning_style']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        user_id = user_model.create_user(
            username=data['username'],
            email=data['email'],
            learning_style=data['learning_style'],
            preferred_difficulty=data.get('preferred_difficulty', 'beginner')
        )
        
        if user_id:
            # Create user profile in recommendation engine
            recommendation_engine.create_user_profile(
                user_id=str(user_id),
                learning_style=data['learning_style'],
                preferred_difficulty=data.get('preferred_difficulty', 'beginner')
            )
            
            return jsonify({
                "message": "User created successfully",
                "user_id": user_id,
                "learning_style": data['learning_style'],
                "preferred_difficulty": data.get('preferred_difficulty', 'beginner')
            }), 201
        else:
            return jsonify({"error": "Failed to create user"}), 400

@app.route('/api/content', methods=['GET'])
def content():
    """Learning content management"""
    learning_style = request.args.get('learning_style')
    
    if learning_style:
        content_items = content_model.get_content_by_style(learning_style)
    else:
        content_items = content_model.get_all_content()
    
    # If no content in database, use sample data from engine
    if not content_items and recommendation_engine.content_df is not None:
        content_items = recommendation_engine.content_df.to_dict('records')
    
    return jsonify({
        "count": len(content_items),
        "content": content_items
    })

@app.route('/api/recommend/<user_id>')
def get_recommendations(user_id):
    """Get personalized recommendations for user"""
    try:
        top_n = int(request.args.get('top_n', 5))
        
        recommendations = recommendation_engine.get_recommendations(
            user_id=user_id, 
            top_n=top_n
        )
        
        return jsonify({
            "user_id": user_id,
            "recommendations": recommendations,
            "count": len(recommendations)
        })
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Recommendation error: {str(e)}"}), 500

@app.route('/api/recommend/explain/<user_id>/<int:content_id>')
def explain_recommendation(user_id, content_id):
    """Explain why a content was recommended"""
    try:
        explanation = recommendation_engine.explain_recommendation(user_id, content_id)
        return jsonify({
            "user_id": user_id,
            "content_id": content_id,
            "explanation": explanation
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/learning-styles')
def get_learning_styles():
    """Get available learning styles"""
    styles = [
        {
            "id": "visual",
            "name": "👁️ Visual",
            "description": "Learn through images, diagrams, charts, and spatial understanding",
            "tips": ["Watch video tutorials", "Use diagrams and mind maps", "Color-code your notes"]
        },
        {
            "id": "auditory", 
            "name": "👂 Auditory",
            "description": "Learn through listening, music, discussions, and verbal explanations",
            "tips": ["Listen to podcasts", "Record and replay lectures", "Explain concepts aloud"]
        },
        {
            "id": "reading",
            "name": "📖 Reading/Writing",
            "description": "Learn through reading texts, writing notes, and written materials",
            "tips": ["Read documentation", "Take detailed notes", "Write summaries"]
        },
        {
            "id": "kinesthetic",
            "name": "🛠️ Kinesthetic",
            "description": "Learn through hands-on experience, practice, and physical activities",
            "tips": ["Practice coding exercises", "Build projects", "Use interactive tools"]
        }
    ]
    
    return jsonify({"learning_styles": styles})

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    db_status = "connected" if recommendation_engine.connect_database() else "disconnected"
    content_count = len(recommendation_engine.content_df) if recommendation_engine.content_df is not None else 0
    users_count = len(recommendation_engine.user_profiles)
    
    return jsonify({
        "status": "healthy" if db_status == "connected" else "degraded",
        "database": db_status,
        "content_count": content_count,
        "users_registered": users_count,
        "recommendation_engine": "active"
    })

@app.route('/api/demo')
def demo():
    """Demo endpoint with sample recommendations"""
    # Create demo user if not exists
    demo_user_id = "demo_user"
    if demo_user_id not in recommendation_engine.user_profiles:
        recommendation_engine.create_user_profile(demo_user_id, "visual", "beginner")
    
    recommendations = recommendation_engine.get_recommendations(demo_user_id, 3)
    
    return jsonify({
        "message": "Demo recommendations for visual learner",
        "user_id": demo_user_id,
        "learning_style": "visual",
        "recommendations": recommendations
    })

if __name__ == '__main__':
    print("🎓 Learning Recommendation System")
    print("=" * 50)
    print("📊 Database:", DB_CONFIG['database'])
    print("🌐 API: http://localhost:5000")
    print("👤 Demo: http://localhost:5000/api/demo")
    print("❤️  Health: http://localhost:5000/api/health")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)