import sqlite3
from datetime import datetime, timedelta

DB_NAME = "behavior.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            depression_score REAL,
            anxiety_level TEXT,
            risk_category TEXT,
            survey_score REAL,
            text_sentiment REAL,
            audio_stress REAL
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(user_id, depression_score, anxiety_level, risk_category, survey_score, text_sentiment, audio_stress):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        INSERT INTO predictions (user_id, depression_score, anxiety_level, risk_category, survey_score, text_sentiment, audio_stress)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, depression_score, anxiety_level, risk_category, survey_score, text_sentiment, audio_stress))
    conn.commit()
    conn.close()

def get_user_history(user_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('SELECT timestamp, depression_score, risk_category FROM predictions WHERE user_id = ? ORDER BY timestamp ASC', (user_id,))
    rows = c.fetchall()
    conn.close()
    
    dates = []
    scores = []
    for row in rows:
        dates.append(row[0])
        scores.append(row[1])
        
    return {"dates": dates, "scores": scores}

def analyze_behavior(user_id):
    """Detect changes last 7 days vs previous 30 days"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    
    now = datetime.now()
    seven_days_ago = now - timedelta(days=7)
    thirty_seven_days_ago = now - timedelta(days=37) # 30 days before the 7 days ago
    
    # recent 7 days
    c.execute('SELECT AVG(depression_score) FROM predictions WHERE user_id = ? AND timestamp >= ?', (user_id, seven_days_ago.isoformat()))
    recent_avg = c.fetchone()[0]
    
    # prev 30
    c.execute('SELECT AVG(depression_score) FROM predictions WHERE user_id = ? AND timestamp >= ? AND timestamp < ?', 
              (user_id, thirty_seven_days_ago.isoformat(), seven_days_ago.isoformat()))
    past_avg = c.fetchone()[0]
    
    conn.close()
    
    if recent_avg is None:
        return "Not enough recent data to determine behavioral trend."
    
    if past_avg is None:
        return "Baseline established. We need a few more weeks of check-ins to map your long-term trend."
        
    diff = recent_avg - past_avg
    if diff > 10:
        return "Increased negative sentiment/risk detected compared to last month. We strongly encourage leaning on your support systems."
    elif diff < -10:
        return "Positive improvement detected compared to last month. Your resilience is showing!"
    else:
        return "Your behavioral patterns describe relatively stable mental states over the last month."
