import sqlite3
from config import DB_PATH

def get_connection():
    return sqlite3.connect(DB_PATH)

def add_columns():
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("ALTER TABLE acts ADD COLUMN embedding BLOB")
    except:
        print("acts.embedding exists")

    try:
        cursor.execute("ALTER TABLE acts ADD COLUMN embedding_model_name TEXT")
    except:
        print("acts.embedding_model_name exists")

    try:
        cursor.execute("ALTER TABLE judgements ADD COLUMN embedding BLOB")
    except:
        print("judgements.embedding exists")

    try:
        cursor.execute("ALTER TABLE judgements ADD COLUMN embedding_model_name TEXT")
    except:
        print("judgements.embedding_model_name exists")

    conn.commit()
    conn.close()

if __name__ == "__main__":
    add_columns()