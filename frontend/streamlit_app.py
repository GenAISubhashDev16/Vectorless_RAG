
import streamlit as st
import requests

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Vectorless RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# --------------------------------
# Session State
# --------------------------------

if "uploaded" not in st.session_state:
    st.session_state.uploaded = False

if "filename" not in st.session_state:
    st.session_state.filename = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------
# Custom Styling
# --------------------------------

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #2563eb;
}
.subtitle {
    color: #777;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------
# Header
# --------------------------------

st.markdown(
    '<p class="main-title">🤖 Vectorless RAG Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Ask questions from your PDF and TXT documents using BM25 and OpenAI.</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# Sidebar
# --------------------------------

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"]
    )

    if st.button("Upload Document", use_container_width=True):

        if uploaded_file is None:
            st.warning("Please select a document first.")

        else:
            try:
                with st.spinner("Uploading and processing document..."):

                    response = requests.post(
                        f"{API_URL}/upload",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type or "application/octet-stream"
                            )
                        },
                        timeout=120
                    )

                if response.status_code == 200:

                    data = response.json()

                    st.session_state.uploaded = True
                    st.session_state.filename = data["filename"]
                    st.session_state.chat_history = []

                    st.success("Document uploaded successfully!")

                    st.write("**Filename:**", data["filename"])
                    st.write(
                        "**Total characters:**",
                        data["total_characters"]
                    )
                    st.write(
                        "**Total chunks:**",
                        data["total_chunks"]
                    )

                else:
                    st.error(response.text)

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI. Start the backend first.")

            except requests.exceptions.RequestException as e:
                st.error(f"Upload failed: {e}")

    st.divider()

    st.subheader("📌 Active Document")

    if st.session_state.uploaded:
        st.success("Document ready")
        st.write(st.session_state.filename)
    else:
        st.info("No document uploaded yet.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------
# Main Chat Interface
# --------------------------------

st.subheader("💬 Ask Your Document")

if not st.session_state.uploaded:

    st.info("Please upload a PDF or TXT document from the sidebar to start.")

else:

    st.success("Your document is ready. Ask your question below.")

    # Display chat history
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            if chat["sources"]:
                with st.expander("View Retrieved Sources"):

                    for i, source in enumerate(chat["sources"]):
                        st.markdown(f"**Source {i + 1}**")
                        st.write(source["chunk"])
                        st.caption(
                            f"BM25 Score: {source['score']}"
                        )

    # Chat input
    question = st.chat_input("Ask something about your document...")

    if question:

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching document and generating answer..."):

                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": question,
                            "top_k": 3
                        },
                        timeout=120
                    )

                if response.status_code == 200:

                    data = response.json()

                    answer = data["answer"]
                    sources = data.get("sources", [])

                    st.write(answer)

                    if sources:
                        with st.expander("View Retrieved Sources"):

                            for i, source in enumerate(sources):
                                st.markdown(f"**Source {i + 1}**")
                                st.write(source["chunk"])
                                st.caption(
                                    f"BM25 Score: {source['score']}"
                                )

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })

                else:
                    st.error(response.text)

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI backend.")

            except requests.exceptions.RequestException as e:
                st.error(f"Question failed: {e}")
