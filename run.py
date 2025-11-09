#!/usr/bin/env python3
"""
Main entry point for the Learning Recommendation System
"""

import os
import sys

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.app import app
from config import Config

if __name__ == '__main__':
    config = Config()
    
    print("🎓 Learning Recommendation System")
    print("=" * 40)
    print(f"📊 Database: {config.DB_NAME}")
    print(f"🌐 API: http://{config.API_HOST}:{config.API_PORT}")
    print("=" * 40)
    
    app.run(
        host=config.API_HOST,
        port=config.API_PORT,
        debug=config.DEBUG
    )