import sqlite3
import numpy as np

DB_PATH = "acts_and_judgment.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("----- ACTS TABLE CHECK -----")

# 1. Count check
cursor.execute("SELECT COUNT(*) FROM acts WHERE embedding IS NOT NULL")
acts_count = cursor.fetchone()[0]
print("Acts rows with embedding:", acts_count)

# 2. Sample data check
cursor.execute("SELECT embedding FROM acts WHERE embedding IS NOT NULL LIMIT 1")
row = cursor.fetchone()

if row:
    emb = np.frombuffer(row[0], dtype=np.float32)
    print("Acts embedding exists ✅")
    print("Acts embedding length:", len(emb))
else:
    print("No embedding found in acts ❌")


print("\n----- JUDGEMENTS TABLE CHECK -----")

# 3. Count check
cursor.execute("SELECT COUNT(*) FROM judgements WHERE embedding IS NOT NULL")
jud_count = cursor.fetchone()[0]
print("Judgements rows with embedding:", jud_count)

# 4. Sample data check
cursor.execute("SELECT embedding FROM judgements WHERE embedding IS NOT NULL LIMIT 1")
row = cursor.fetchone()

if row:
    emb = np.frombuffer(row[0], dtype=np.float32)
    print("Judgements embedding exists ✅")
    print("Judgements embedding length:", len(emb))
else:
    print("No embedding found in judgements ❌")

conn.close()