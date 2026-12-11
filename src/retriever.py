from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def get_retriever(persist_directory: str = "chroma_db", k: int = 2):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    # 3. Return the retriever object
    return vector_store.as_retriever(search_kwargs={"k": k})