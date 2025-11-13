import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time
import sys

# --- Configuration ---
CSV_FILE = 'bhagvad_gita.csv' 
INDEX_FILE = 'gita_index.faiss'

# 1. UPGRADED MODEL for better nuance and semantic understanding
MODEL_NAME = 'paraphrase-multilingual-mpnet-base-v2'

# --- Main Script ---
if __name__ == "__main__":
    try:
        print(f"Loading data from {CSV_FILE}...")
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print(f"Error: The file {CSV_FILE} was not found.")
        print("Please make sure you have renamed your 'bhagvad_gita.csc' file to 'bhagvad_gita.csv'.")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while reading the CSV: {e}")
        sys.exit(1)

    print(f"Successfully loaded {len(df)} shlokas.")

    # 1. Prepare the text for embedding
    print("Preparing text for embedding with 'solution-framing'...")
    
    # Fill any potential missing values (NaN) with empty strings
    df = df.fillna('')
    
    # 2. NEW "FRAMED" VERSION
    # This helps match "I need wisdom on..." to "This provides wisdom on..."
    df['text_to_embed'] = df.apply(
        lambda row: f"Wisdom on the topic of: {row['meaning_in_english']} "
                    f"Context and meaning: {row['meaning_in_hindi']} "
                    f"Verse number {row['verse_number']}",
        axis=1
    )

    print(f"Sample text to embed:\n{df['text_to_embed'].iloc[0]}")

    # 2. Load the Sentence Transformer model
    print(f"Loading sentence transformer model: {MODEL_NAME}...")
    start_time = time.time()
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model loaded in {time.time() - start_time:.2f} seconds.")

    # 3. Create embeddings
    print("Creating embeddings for all shlokas... (This may take a few minutes with the new model)")
    start_time = time.time()
    embeddings = model.encode(df['text_to_embed'].tolist(), show_progress_bar=True)
    print(f"Embeddings created in {time.time() - start_time:.2f} seconds.")
    print(f"Embeddings shape: {embeddings.shape}")

    # 4. Create and save the FAISS index
    d = embeddings.shape[1]  # Dimension of embeddings
    
    print(f"Creating FAISS index (IndexFlatL2) with dimension {d}...")
    index = faiss.IndexFlatL2(d)
    
    # Add embeddings to the index. FAISS requires float32.
    index.add(np.array(embeddings).astype('float32'))
    
    print(f"Total vectors in index: {index.ntotal}")

    print(f"Saving index to {INDEX_FILE}...")
    faiss.write_index(index, INDEX_FILE)
    
    print("\n--- Success! ---")
    print(f"Offline indexing is complete. The index is saved as '{INDEX_FILE}'.")
    print("You can now run the Streamlit app:")
    print("\nstreamlit run app.py\n")