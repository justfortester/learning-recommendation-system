import mysql.connector
from datetime import datetime
from typing import Optional, Dict, Any

class UserModel:
    """User model for handling user data and learning preferences"""
    
    def __init__(self, db_config: Dict[str, Any]):
        self.db_config = db_config
    
    def connect(self):
        """Create database connection"""
        return mysql.connector.connect(**self.db_config)
    
    def create_user(self, username: str, email: str, learning_style: str) -> Optional[int]:
        """Create new user and return user ID"""
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            query = """
            INSERT INTO users (username, email, learning_style) 
            VALUES (%s, %s, %s)
            """
            cursor.execute(query, (username, email, learning_style))
            conn.commit()
            return cursor.lastrowid
        except mysql.connector.Error as e:
            print(f"Error creating user: {e}")
            return None
        finally:
            cursor.close()
            conn.close()
    
    def get_user(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Get user by ID"""
        conn = self.connect()
        cursor = conn.cursor(dictionary=True)
        
        try:
            query = "SELECT * FROM users WHERE id = %s"
            cursor.execute(query, (user_id,))
            return cursor.fetchone()
        except mysql.connector.Error as e:
            print(f"Error getting user: {e}")
            return None
        finally:
            cursor.close()
            conn.close()
    
    def update_learning_style(self, user_id: int, learning_style: str) -> bool:
        """Update user's learning style preference"""
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            query = "UPDATE users SET learning_style = %s WHERE id = %s"
            cursor.execute(query, (learning_style, user_id))
            conn.commit()
            return cursor.rowcount > 0
        except mysql.connector.Error as e:
            print(f"Error updating learning style: {e}")
            return False
        finally:
            cursor.close()
            conn.close()


class ContentModel:
    """Content model for handling learning materials"""
    
    def __init__(self, db_config: Dict[str, Any]):
        self.db_config = db_config
    
    def connect(self):
        """Create database connection"""
        return mysql.connector.connect(**self.db_config)
    
    def get_all_content(self) -> list:
        """Get all learning content"""
        conn = self.connect()
        cursor = conn.cursor(dictionary=True)
        
        try:
            query = "SELECT * FROM content ORDER BY id"
            cursor.execute(query)
            return cursor.fetchall()
        except mysql.connector.Error as e:
            print(f"Error getting content: {e}")
            return []
        finally:
            cursor.close()
            conn.close()
    
    def get_content_by_style(self, learning_style: str) -> list:
        """Get content by specific learning style"""
        conn = self.connect()
        cursor = conn.cursor(dictionary=True)
        
        try:
            query = "SELECT * FROM content WHERE learning_style = %s"
            cursor.execute(query, (learning_style,))
            return cursor.fetchall()
        except mysql.connector.Error as e:
            print(f"Error getting content by style: {e}")
            return []
        finally:
            cursor.close()
            conn.close()
    
    def add_content(self, title: str, content_type: str, learning_style: str, 
                   difficulty_level: str, description: str = "") -> Optional[int]:
        """Add new learning content"""
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            query = """
            INSERT INTO content (title, description, content_type, learning_style, difficulty_level)
            VALUES (%s, %s, %s, %s, %s)
            """
            cursor.execute(query, (title, description, content_type, learning_style, difficulty_level))
            conn.commit()
            return cursor.lastrowid
        except mysql.connector.Error as e:
            print(f"Error adding content: {e}")
            return None
        finally:
            cursor.close()
            conn.close()