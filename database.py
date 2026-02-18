import sqlite3
import datetime
import os

class Database:
    def __init__(self, db_path='defects.db'):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Initialize the database with the defects table."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS defects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    class_id INTEGER,
                    confidence REAL
                )
            ''')
            conn.commit()

    def log_defect(self, class_id, confidence):
        """Log a detected defect with timestamp."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                timestamp = datetime.datetime.now().isoformat()
                cursor.execute('INSERT INTO defects (timestamp, class_id, confidence) VALUES (?, ?, ?)', 
                               (timestamp, class_id, confidence))
                conn.commit()
        except Exception as e:
            print(f"Error logging defect: {e}")

    def get_recent_defects(self, limit=10):
        """Retrieve recent defects for the dashboard."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM defects ORDER BY timestamp DESC LIMIT ?', (limit,))
                rows = cursor.fetchall()
                return rows
        except Exception as e:
            print(f"Error fetching defects: {e}")
            return []
