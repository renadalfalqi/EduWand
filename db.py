# db.py
import sqlite3

DB_PATH = "eduwand.db"


def get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    """
    Create the table if it doesn't exist.
    Now it stores:
    - student answer
    - points_after (student magic points after this answer)
    - reason (e.g. 'confusing')
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS user_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            grade INTEGER,
            topic TEXT,
            question_stem TEXT,
            user_answer TEXT,
            is_correct INTEGER,
            level TEXT,
            points_after INTEGER,
            reason TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def save_answer(
    session_id: str,
    grade: int,
    topic: str,
    stem: str,
    user_answer: str,
    is_correct: bool,
    level: str,
    points_after: int,
    reason: str | None = None,
):
    """
    Save one student attempt to DB.
    `reason` is optional (e.g. "confusing" when student presses "I don't understand")
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO user_answers
        (session_id, grade, topic, question_stem, user_answer, is_correct, level, points_after, reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            grade,
            topic,
            stem,
            user_answer,
            1 if is_correct else 0,
            level,
            points_after,
            reason,
        ),
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print("Database initialized ✅")
