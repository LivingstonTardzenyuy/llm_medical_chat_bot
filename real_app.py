from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langserve import add_routes
from fastapi import FastAPI
from pinecone import Pinecone
import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings  


load_dotenv()

# Pinecone setup (same as store_index.py)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "medical-chatbot"

# Load your existing Pinecone index
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings,
    pinecone_api_key=PINECONE_API_KEY
)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Chat model
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    api_key=OPENAI_API_KEY
)

def format_docs(docs):
    """Format documents for prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

# RAG Chain
rag_prompt = ChatPromptTemplate.from_template(
    """You are a helpful medical assistant. Answer based ONLY on the provided context.

Context:
{context}

Question: {question}

Answer:"""
)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)

# FastAPI app
app = FastAPI(
    title="Medical Chatbot",
    version="1.0",
    description="Chat with your medical documents"
)

# Add LangServe routes
add_routes(
    app,
    rag_chain,
    path="/chat"  # Test at: http://localhost:8000/chat/playground/
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)