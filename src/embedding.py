from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

def create_vector_store(chunks: list[Document], persist_directory: str = "chroma_db"):
    # 1. Initialize embeddings
    # We use a small, efficient model perfect for this kind of task
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Create vector store from documents
    # This converts text to vectors and saves them in the chroma_db folder
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    # 3. Return the store
    return vector_store