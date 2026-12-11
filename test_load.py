from src.ingestion import load_documents, split_documents
from src.embedding import create_vector_store
from src.retriever import get_retriever
from src.generator import generate_answer

files = ["data/sample_career.txt", "data/sample_resume_tips.txt"]
docs = load_documents(files)

print(f"Original documents: {len(docs)}")

# Split them into chunks
chunks = split_documents(docs)

print(f"Total chunks created: {len(chunks)}")
for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk.page_content)


chunks = split_documents(docs)

print(f"Creating vector store with {len(chunks)} chunks...")
vector_store = create_vector_store(chunks)

print("✅ Vector store created and saved to 'chroma_db' folder!")


print("Initializing retriever...")
retriever = get_retriever()

# Let's try a test query
query = "What skills are needed for software engineers?"
print(f"\n🔍 Searching for: '{query}'")

relevant_docs = retriever.invoke(query)

print(f"Found {len(relevant_docs)} relevant chunks:")
for i, doc in enumerate(relevant_docs):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)

# --- NEW GENERATION STEP ---
print("\n" + "="*50)
print("🤖 Generating Answer...")
print("="*50)

# Combine the content of all retrieved docs into one string
context = "\n\n".join([doc.page_content for doc in relevant_docs])

answer = generate_answer(query, context)
print(answer)