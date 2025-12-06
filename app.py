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
from typing import List
import numpy as np


load_dotenv()

# Pinecone setup (same as store_index.py)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "medical-chatbot"


openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    api_key=OPENAI_API_KEY
)


def project_to_384dims(embedding_1536: List[float]) -> List[float]:
    """Project 1536-dim OpenAI embedding to 384-dim for your Pinecone index."""
    embedding_array = np.array(embedding_1536)
    # Simple projection: PCA-like truncation + normalization
    projected = embedding_array[:384]  # Take first 384 dims
    projected = projected / np.linalg.norm(projected)  # Normalize
    return projected.tolist()

class ProjectionEmbeddings:
    """Wrapper to project OpenAI embeddings to 384 dims with async support."""
    def __init__(self, base_embeddings):
        self.base_embeddings = base_embeddings
    
    def embed_query(self, text):
        """Sync embed query."""
        embedding_1536 = self.base_embeddings.embed_query(text)
        return project_to_384dims(embedding_1536)
    
    async def aembed_query(self, text):
        """✅ ASYNC embed query - LangChain requires this."""
        embedding_1536 = await self.base_embeddings.aembed_query(text)
        return project_to_384dims(embedding_1536)
    
    def embed_documents(self, texts):
        """Sync embed documents."""
        embeddings_1536 = self.base_embeddings.embed_documents(texts)
        return [project_to_384dims(e) for e in embeddings_1536]
    
    async def aembed_documents(self, texts):
        """✅ ASYNC embed documents - LangChain requires this."""
        embeddings_1536 = await self.base_embeddings.aembed_documents(texts)
        return [project_to_384dims(e) for e in embeddings_1536]
# ✅ Use projected embeddings (384 dims - matches your index)
embeddings = ProjectionEmbeddings(openai_embeddings)

# Load Pinecone (384 dims)
vectorstore = PineconeVectorStore(
    index_name="medical-chatbot",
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
    """You are a helpful medical assistant created by Tele-Epilpesy ownner Kongnyuy Livingston. Answer based ONLY on the provided context.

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
    import socket
    port = 8000
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('localhost', port)) != 0:
                break
            port += 1
    
    print(f"🚀 Starting on port {port}")
    uvicorn.run("app:app", host="localhost", port=port, reload=True)