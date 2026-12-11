import os
import streamlit as st
from dotenv import load_dotenv
from src.ingestion import load_documents, split_documents
from src.embedding import create_vector_store
from src.retriever import get_retriever
from src.generator import generate_answer

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(page_title="Career Guidance RAG", layout="wide")
st.title("🎓 Career Guidance Assistant")
st.markdown("Upload your career-related documents (PDF/TXT) and ask questions!")

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False

# --- Sidebar: Document Upload ---
with st.sidebar:
    st.header("📂 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files", 
        type=["pdf", "txt"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        with st.spinner("Processing documents..."):
            # Save uploaded files temporarily
            temp_dir = "temp_uploads"
            os.makedirs(temp_dir, exist_ok=True)
            file_paths = []
            
            for file in uploaded_files:
                file_path = os.path.join(temp_dir, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                file_paths.append(file_path)
            
            # Run Ingestion Pipeline
            docs = load_documents(file_paths)
            chunks = split_documents(docs)
            create_vector_store(chunks)
            
            st.success(f"✅ Processed {len(docs)} documents into {len(chunks)} chunks!")
            st.session_state.vector_store_ready = True
            
            # Cleanup temp files (optional, but good practice)
            # for path in file_paths:
            #     os.remove(path)

# --- Main Chat Interface ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("🔍 View Sources"):
                for i, doc in enumerate(message["sources"]):
                    st.markdown(f"**Source {i+1}:** {doc.metadata.get('source', 'Unknown')}")
                    st.text(doc.page_content[:200] + "...")

# User Input
if prompt := st.chat_input("Ask a question about careers..."):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate AI Response
    with st.chat_message("assistant"):
        if not st.session_state.vector_store_ready:
            st.warning("Please upload documents first to start the conversation.")
        else:
            with st.spinner("Thinking..."):
                try:
                    retriever = get_retriever()
                    relevant_docs = retriever.invoke(prompt)
                    
                    if not relevant_docs:
                        answer = "I couldn't find any relevant information in the uploaded documents."
                        sources = []
                    else:
                        context = "\n\n".join([doc.page_content for doc in relevant_docs])
                        answer = generate_answer(prompt, context)
                        sources = relevant_docs
                    
                    st.markdown(answer)
                    
                    # Add to history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                    
                    # Show sources in an expander below the message
                    if sources:
                        with st.expander("🔍 View Sources"):
                            for i, doc in enumerate(sources):
                                st.markdown(f"**Source {i+1}:** {doc.metadata.get('source', 'Unknown')}")
                                st.text(doc.page_content[:300] + "...")
                                
                except Exception as e:
                    st.error(f"An error occurred: {e}")