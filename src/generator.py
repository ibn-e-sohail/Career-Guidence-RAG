import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# Load environment variables from .env file
load_dotenv()

def generate_answer(question: str, context: str) -> str:
    """
    Generates an answer using Groq LLM based on the provided context.
    """
    # Initialize the LLM with a model available in your list
    llm = ChatGroq(
        temperature=0, 
        model_name="qwen/qwen3.8-27b", 
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Define the prompt template
    template = """You are a helpful career guidance assistant. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. 
    
    Context: {context}
    Question: {question}
    
    Helpful Answer:"""
    
    prompt = PromptTemplate.from_template(template)
    
    # Format the prompt with the actual data
    formatted_prompt = prompt.format(context=context, question=question)
    
    # Invoke the LLM
    response = llm.invoke(formatted_prompt)
    
    return response.content