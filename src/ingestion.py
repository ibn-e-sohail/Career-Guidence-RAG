from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(file_paths: list[str]) -> list[Document]:
    all_docs = []
    
    for path in file_paths:
        if path.endswith('.pdf'):
            loader = PyPDFLoader(path)
        elif path.endswith('.txt'):
            loader = TextLoader(path)
        else:
            print(f"Skipping unsupported file: {path}")
            continue
            
        # This line actually reads the file and creates Document objects
        docs = loader.load()
        all_docs.extend(docs)
        
    # This line sends the list back to whoever called the function
    return all_docs


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    # Initialize the splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    # Perform the splitting
    splits = text_splitter.split_documents(docs)
    
    return splits