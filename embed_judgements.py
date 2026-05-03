import numpy as np
from db_utils import get_connection
from model import get_batch_embeddings, chunk_text_by_tokens
from config import LIMIT, BATCH_SIZE

def run():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT rowid, full_text FROM judgements LIMIT ?", (LIMIT,))
    rows = cursor.fetchall()

    for rowid, text in rows:
        if text is None or text.strip() == "":
            continue

        chunks = chunk_text_by_tokens(text)

        embeddings = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i+BATCH_SIZE]
            batch_emb = get_batch_embeddings(batch)
            embeddings.extend(batch_emb)

        final_embedding = np.mean(embeddings, axis=0)
        emb_blob = final_embedding.tobytes()

        cursor.execute("""
            UPDATE judgements
            SET embedding = ?, embedding_model_name = ?
            WHERE rowid = ?
        """, (emb_blob, "inlegalbert", rowid))

    conn.commit()
    conn.close()

    print("Judgements embedding DONE")

if __name__ == "__main__":
    run()