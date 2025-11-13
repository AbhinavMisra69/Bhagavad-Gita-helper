import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time
import requests
import json

# --- Configuration ---
CSV_FILE = 'bhagvad_gita.csv'
INDEX_FILE = 'gita_index.faiss'
# 1. UPGRADED MODEL (must match offline_index.py)
MODEL_NAME = 'paraphrase-multilingual-mpnet-base-v2'
TOP_K = 3  # Number of relevant shlokas to return
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent"

# --- Caching Functions (for performance) ---

@st.cache_resource
def load_model():
    """Loads the Sentence Transformer model."""
    print(f"Cache miss: Loading model {MODEL_NAME}")
    return SentenceTransformer(MODEL_NAME)

@st.cache_resource
def load_index():
    """Loads the FAISS index."""
    print(f"Cache miss: Loading FAISS index from {INDEX_FILE}")
    try:
        return faiss.read_index(INDEX_FILE)
    except Exception as e:
        print(f"Error loading FAISS index: {e}")
        return None

@st.cache_data
def load_data():
    """Loads the Gita CSV data."""
    print(f"Cache miss: Loading data from {CSV_FILE}")
    try:
        df = pd.read_csv(CSV_FILE)
        df = df.fillna('')  # Fill NaN values to avoid errors during display
        return df
    except FileNotFoundError:
        print(f"Error: {CSV_FILE} not found.")
        return None
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None

# --- Gemini API Call Function ---


def make_gemini_call(api_key, payload, max_retries=3, delay=1):
    """
    Reusable function for making Gemini API calls with exponential backoff.
    """
    headers = {"Content-Type": "application/json"}
    url = f"{GEMINI_API_URL}?key={api_key}"

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
            response.raise_for_status() 
            result = response.json()

            if "candidates" in result and result["candidates"]:
                text = result["candidates"][0]["content"]["parts"][0]["text"]
                return text
            else:
                print(f"API Error: Unexpected response format: {result}")
                return None

        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            print(f"Attempt {attempt + 1} of {max_retries} failed. Retrying in {delay}s...")
            time.sleep(delay)
            delay *= 2

    return None

def get_refined_query(query, api_key):
    """
    Transforms a specific user query into a general, philosophical question.
    """
    print(f"Original query: {query}")
    system_prompt = (
        "You are an expert in philosophy. Your task is to transform a specific, personal problem into a general, underlying spiritual question. "
        "Do not answer the question. Just provide the transformed question."
        "Respond in the same language as the user's problem."
        "Example 1: 'My girlfriend left me.' -> 'How to deal with attachment and loss.'"
        "Example 2: 'I am angry at my boss.' -> 'How to manage anger when faced with injustice.'"
    )

    user_prompt = f"Here is the user's problem: \"{query}\"\n\nTransformed question:"

    payload = { "contents": [{"parts": [{"text": user_prompt}]}], "systemInstruction": {"parts": [{"text": system_prompt}]}, }

    transformed_query = make_gemini_call(api_key, payload)

    if transformed_query:
        print(f"Transformed query: {transformed_query}")
        return transformed_query
    else:
        return query

def get_gemini_summary(original_query, context, api_key):
    """
    Calls Gemini to generate a summary, bridging the user's problem with Gita's wisdom.
    """
    system_prompt = (
        "You are a wise and compassionate spiritual mentor. Your only source of knowledge is the Bhagavad Gita, specifically the shlokas provided. "
        "Your task is to bridge the user's specific problem with the general wisdom of the shlokas. "
        "Structure your response: 1. Acknowledge the user's specific pain. 2. Introduce the general theme from the shlokas. 3. Explain how the shlokas (citing verse numbers) provide guidance. 4. Give actionable advice based ONLY on these verses."
    )

    user_prompt = f"User's Problem: \"{original_query}\"\n\nRelevant Shlokas from Bhagavad Gita:\n---\n{context}\n---\n\nPlease provide guidance based only on these shlokas."

    payload = { "contents": [{"parts": [{"text": user_prompt}]}], "systemInstruction": {"parts": [{"text": system_prompt}]}, }

    summary = make_gemini_call(api_key, payload)

    if summary:
        return summary
    else:
        return "Error: The AI mentor is currently unavailable."

# --- Main Application Logic ---

def find_relevant_shlokas(query, model, index, df, top_k):
    """
    1. Embeds the query
    2. Searches the FAISS index
    3. Returns the top_k relevant rows from the DataFrame
    """
    start_time = time.time()
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    distances, indices = index.search(query_embedding, top_k)
    results_df = df.iloc[indices[0]]
    print(f"Search completed in {time.time() - start_time:.4f} seconds.")
    return results_df, distances[0]

def main():
    # --- Page Setup ---
    st.set_page_config(
        page_title="Gita AI Mentor",
        page_icon="🕉️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # --- Sidebar ---
    with st.sidebar:
        st.title("About Gita AI Mentor")
        st.info(
            "This application uses AI (Semantic Search and RAG) to find "
            "relevant shlokas from the Bhagavad Gita that match your "
            "real-life problems."
        )
        st.markdown(
            "**Disclaimer:** This is a tool for spiritual exploration "
            "and is **not** a substitute for professional mental health advice."
        )
        st.markdown("---")
        st.markdown(
            "**Technology Used:**\n"
            "- Streamlit\n"
            "- SentenceTransformers\n"
            "- FAISS\n"
            "- Pandas\n"
            "- Google Gemini API"
        )

    # --- Main Page ---
    st.title("🕉️ Gita AI Mentor")
    st.markdown("### Find timeless wisdom for your modern problems")

    # --- Load Resources ---
    model = load_model()
    index = load_index()
    df = load_data()
    
    # --- Check for API Key ---
    api_key = st.secrets.get("GEMINI_API_KEY")
    
    if not api_key:
        st.warning(
            "**AI Summary is disabled.**\n\n"
            "To enable AI-generated summaries, please add your `GEMINI_API_KEY` "
            "to a file named `.streamlit/secrets.toml`. See the `README.md` for instructions. "
            "You can still search for relevant shlokas.",
            icon="⚠️"
        )

    # --- Error Handling for missing files ---
    if model is None or index is None or df is None:
        if df is None:
            st.error(f"Error: Could not load data from '{CSV_FILE}'.")
            st.markdown(f"Please make sure the file **`{CSV_FILE}`** is in the same directory as `app.py`.")
            st.markdown("If your file is named `bhagvad_gita.csc`, please rename it to `bhagvad_gita.csv`.")
        if index is None:
            st.error(f"Error: Could not load vector index from '{INDEX_FILE}'.")
            st.markdown("Did you run the `offline_index.py` script first?")
            st.code("python3 offline_index.py")
        st.stop()
        
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if api_key:
        st.success(f"Successfully loaded model, data ({len(df)} shlokas), vector index, and AI Mentor!")
    else:
        st.info(f"Loaded model, data ({len(df)} shlokas), and vector index. AI Mentor is OFF.")

    # --- User Input ---
    user_query = st.text_area(
        "Describe your problem, situation, or question in English, Hindi, or Hinglish:",
        height=150,
        placeholder="e.g., 'I feel lost and don't know my purpose' or 'मुझे बहुत गुस्सा आता है' or 'I am afraid of losing a loved one'"
    )

    if st.button("Search for Wisdom", type="primary", use_container_width=True):
        if user_query:
            # --- NEW STEP 1: Transform Query ---
            transformed_query = user_query
            with st.spinner("Analyzing the deep nature of your question..."):
                transformed_query = get_refined_query(user_query, api_key)
                if transformed_query != user_query:
                    st.info(f"**Searching for wisdom on:** *{transformed_query}*")

            # --- STEP 2: Retrieve Shlokas (using transformed query) ---
            with st.spinner("Searching the ancient texts..."):
                results_df, distances = find_relevant_shlokas(transformed_query, model, index, df, TOP_K)

            # --- STEP 3: Generate Summary (using ORIGINAL query) ---
            summary_response = None
            if results_df is not None:
                with st.spinner("Your AI Mentor is reflecting..."):
                    context_parts = []
                    for _, row in results_df.iterrows():
                        context_parts.append(
                            f"Verse {row['verse_number']}: {row['meaning_in_english']}"
                        )
                    context_string = "\n---\n".join(context_parts)

                    summary_response = get_gemini_summary(user_query, context_string, api_key)

            # --- Display Results ---
            if summary_response:
                st.subheader("🌟 Your AI Mentor's Guidance")
                st.markdown(summary_response)
                st.subheader("Wisdom from the Gita this advice is based on:")
            else:
                st.subheader("Here is the most relevant wisdom I found:")

            if results_df is not None:
                for i, (idx, row) in enumerate(results_df.iterrows()):
                    # ... (The rest of the display code for the shlokas can remain the same) ...
                    st.markdown(f"### 🎯 Rank {i+1}")
                    with st.container(border=True):
                        st.subheader(f"\"{row['sanskrit_verse_transliteration']}\"")
                        st.markdown(f"**English Meaning:** {row['meaning_in_english']}")
                        st.markdown(f"**Hindi Meaning:** {row['meaning_in_hindi']}")
        else:
            st.warning("Please enter your problem.")

if __name__ == "__main__":
    main()