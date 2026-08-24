import uuid
import json
import requests
import streamlit as st

# --- Configuration ---
API_URL = "http://localhost:8000"

# --- Page Setup & Gemini UI Styling ---
st.set_page_config(page_title="Document Assistant - RAG", page_icon="✨", layout="wide")

st.markdown("""
<style>
    /* Dark Gemini canvas */
    .stApp {
        background-color: #0f1117;
        color: #e3e3e3;
    }
    
    /* Clean up native Streamlit chrome */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar aesthetic */
    section[data-testid="stSidebar"] {
        background-color: #181b24;
        border-right: 1px solid #282c37;
    }
    
    /* New Chat Button Styling */
    div.stButton > button {
        border-radius: 20px;
        background-color: #2b3040;
        color: #ffffff;
        border: 1px solid #3d4458;
        padding: 8px 16px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: #3b4259;
        border-color: #4f5875;
    }
    
    /* Meta pill badge styling */
    .meta-badge {
        font-size: 0.78rem;
        padding: 4px 10px;
        border-radius: 12px;
        background-color: #1e2433;
        color: #8ab4f8;
        border: 1px solid #2d374d;
        display: inline-block;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "user_id" not in st.session_state:
    st.session_state.user_id = "user_001"

if "active_thread_id" not in st.session_state:
    st.session_state.active_thread_id = str(uuid.uuid4())

if "threads" not in st.session_state:
    # Key-value map of {thread_id: title}
    st.session_state.threads = {st.session_state.active_thread_id: "New Conversation"}

# --- Helper Functions ---
def fetch_thread_history(session_id: str):
    """Retrieve history from FastAPI/Redis for a given combined session key."""
    try:
        res = requests.get(f"{API_URL}/history/{session_id}", timeout=5)
        if res.status_code == 200:
            return res.json().get("messages", [])
    except Exception as err:
        st.error(f"Error fetching chat history: {err}")
    return []

def start_new_thread():
    """Generates a fresh thread UUID and shifts active focus to it."""
    new_id = str(uuid.uuid4())
    st.session_state.active_thread_id = new_id
    st.session_state.threads[new_id] = "New Conversation"

# --- Sidebar: Thread Management & History ---
with st.sidebar:
    st.title("✨ Gemini RAG")
    
    # Primary Action: Start a new conversation
    if st.button("➕ New chat", key="btn_new_chat", use_container_width=True):
        start_new_thread()
        st.rerun()

    st.markdown("---")
    
    # Collapsible Recent History Section
    with st.expander("🕒 Recent History", expanded=True):
        if not st.session_state.threads:
            st.caption("No recent conversations.")
        else:
            # Render threads in reverse order (newest on top)
            for thread_id, thread_title in list(st.session_state.threads.items())[::-1]:
                is_active = thread_id == st.session_state.active_thread_id
                prefix = "👉 " if is_active else "💬 "
                
                # Truncate text for UI cleanliness
                display_title = (thread_title[:20] + "..") if len(thread_title) > 20 else thread_title
                label = f"{prefix}{display_title}"
                
                if st.button(label, key=f"recent_{thread_id}", use_container_width=True):
                    st.session_state.active_thread_id = thread_id
                    st.rerun()

    st.markdown("---")
    
    # User identity manager
    with st.expander("👤 User Settings", expanded=False):
        st.session_state.user_id = st.text_input("User ID", value=st.session_state.user_id)

# --- Active Session Construction ---
# Combined composite key passed to Redis/FastAPI backend
active_session = f"{st.session_state.user_id}_{st.session_state.active_thread_id}"

# Retrieve existing messages for active thread
messages = fetch_thread_history(active_session)

# Update sidebar title dynamically if history exists
if messages and st.session_state.threads[st.session_state.active_thread_id] == "New Conversation":
    first_msg = next((m["content"] for m in messages if m["type"] == "human"), "Conversation")
    st.session_state.threads[st.session_state.active_thread_id] = first_msg

# --- Chat Display ---
for msg in messages:
    role = "user" if msg["type"] == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(msg["content"])

# --- Streaming Prompt Input ---
if prompt := st.chat_input("Ask something about your documents..."):
    # Display user input immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # Set initial thread title on first message
    if st.session_state.threads[st.session_state.active_thread_id] == "New Conversation":
        st.session_state.threads[st.session_state.active_thread_id] = prompt

    # Stream bot response
    with st.chat_message("assistant"):
        meta_container = st.empty()
        
        def token_generator():
            try:
                response = requests.post(
                    f"{API_URL}/query_stream/",
                    json={"user_id": active_session, "query": prompt},
                    stream=True,
                    timeout=60
                )
                
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line.decode("utf-8"))
                        
                        # Handle Metadata payload (Intent / Standalone query)
                        if "meta" in data:
                            meta = data["meta"]
                            intent = meta.get("intent", "PDF_QUERY")
                            rephrased = meta.get("rephrased_query", prompt)
                            meta_container.markdown(
                                f'<div class="meta-badge">🎯 Intent: <b>{intent}</b> | 🔎 Search: <i>"{rephrased}"</i></div>',
                                unsafe_allow_html=True
                            )
                        # Handle streaming token payload
                        elif "content" in data:
                            yield data["content"]
            except Exception as err:
                yield f"\n\n❌ **Streaming Connection Error:** `{str(err)}`"

        # Native Streamlit word-by-word streaming wrapper
        st.write_stream(token_generator())