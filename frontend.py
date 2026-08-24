import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚", layout="wide")
st.title("📚 Local PDF RAG Assistant")

with st.sidebar:
    st.header("User Settings")
    user_id = st.text_input("User ID / Session Key", value="user_001")
    
    st.header("PDF Upload")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_file and st.button("Trigger Ingestion"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        with st.spinner("Processing & indexing PDF..."):
            res = requests.post(f"{API_URL}/upload_pdf/", files=files)
            if res.status_code == 200:
                st.success(f"Indexed! {res.json()['num_chunks']} total chunks available.")
            else:
                st.error("Failed to process document.")

st.subheader("Chat Interface")

# Fetch Redis chat history via FastAPI endpoint
if user_id:
    res = requests.get(f"{API_URL}/history/{user_id}")
    if res.status_code == 200:
        for msg in res.json().get("messages", []):
            role = "user" if msg["type"] == "human" else "assistant"
            with st.chat_message(role):
                st.markdown(msg["content"])

if prompt := st.chat_input("Ask something about your PDFs..."):
    st.chat_message("user").markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            res = requests.post(
                f"{API_URL}/query/",
                json={"user_id": user_id, "query": prompt}
            )
            if res.status_code == 200:
                data = res.json()
                st.caption(f"Intent: `{data['intent']}` | Standalone Query: *{data['rephrased_query']}*")
                st.markdown(data["response"])
            else:
                st.error("API error processing request.")
                