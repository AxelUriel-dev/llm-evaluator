import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results", "benchmark.db")

def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            model_id TEXT NOT NULL,
            prompt TEXT NOT NULL,
            expected TEXT,
            category TEXT,
            response TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            latency_ms REAL,
            cost_usd REAL,
            score REAL,
            accuracy REAL,
            clarity REAL,
            completeness REAL,
            reasoning TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_result(model_id: str, prompt: str, expected: str, category: str,
                result: dict, evaluation: dict = None):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO results (
            timestamp, model_id, prompt, expected, category,
            response, input_tokens, output_tokens, latency_ms, cost_usd,
            score, accuracy, clarity, completeness, reasoning
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        model_id,
        prompt,
        expected or "",
        category,
        result.get("content", ""),
        result.get("input_tokens", 0),
        result.get("output_tokens", 0),
        result.get("latency_ms", 0),
        result.get("cost_usd", 0),
        evaluation.get("score", 0) if evaluation else None,
        evaluation.get("accuracy", 0) if evaluation else None,
        evaluation.get("clarity", 0) if evaluation else None,
        evaluation.get("completeness", 0) if evaluation else None,
        evaluation.get("reasoning", "") if evaluation else None,
    ))
    conn.commit()
    conn.close()

def get_history(limit: int = 50):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT timestamp, model_id, category, prompt, latency_ms,
               input_tokens + output_tokens as total_tokens,
               cost_usd, score
        FROM results
        ORDER BY timestamp DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_stats_by_model():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT model_id,
               COUNT(*) as total_pruebas,
               ROUND(AVG(latency_ms), 0) as latencia_promedio,
               ROUND(AVG(input_tokens + output_tokens), 0) as tokens_promedio,
               ROUND(AVG(cost_usd), 6) as costo_promedio,
               ROUND(AVG(score), 1) as score_promedio
        FROM results
        WHERE score IS NOT NULL
        GROUP BY model_id
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_all_results_for_export():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT timestamp, model_id, category, prompt, expected,
               response, input_tokens, output_tokens, latency_ms,
               cost_usd, score, accuracy, clarity, completeness, reasoning
        FROM results
        ORDER BY timestamp DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows