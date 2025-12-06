# from pinecone import Pinecone
# import os
# from src.helper import load_pdf_files, filter_to_minimal_docs, text_split, download_embeddings
# from pinecone import Pinecone, ServerlessSpec
# from langchain_pinecone import PineconeVectorStore
# # from langchain_core.chains import RetrievalQA
# # from langchain_core.llms import OpenAI
# from langchain_core.prompts.chat import ChatPromptTemplate
# from src.prompt import system_prompt
# from dotenv import load_dotenv


from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from src.helper import load_pdf_files, filter_to_minimal_docs, text_split, download_embeddings

from langchain_openai import OpenAIEmbeddings
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY



# call our function.
extracted_data = load_pdf_files('data/')
minimal_docs = filter_to_minimal_docs(extracted_data)
text_chunks = text_split(minimal_docs)

embeddings = download_embeddings()

PINECONE_API_KEY = PINECONE_API_KEY
pc = Pinecone(
    api_key = PINECONE_API_KEY,
)



index_name = "medical-chatbot"

if not pc.has_index(index_name):
  pc.create_index(
      name = index_name,
    #   dimension = 384,  # Dimension og our embeddings
      dimension=1536,  # ✅ OpenAI embedding dimension
      metric = "cosine",
      spec = ServerlessSpec(
          cloud="aws", region="us-east-1"
      )
  )

index = pc.Index(index_name)


# NEW (batch upsert - Pinecone safe)
print(f"Upserting {len(text_chunks)} chunks in small batches...")

# Create vectorstore once (empty)
docsearch = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings,
    pinecone_api_key=PINECONE_API_KEY
)

# Upsert in small batches (Pinecone limit: ~100 vectors/batch)
batch_size = 50
for i in range(0, len(text_chunks), batch_size):
    batch = text_chunks[i:i+batch_size]
    print(f"  📦 Batch {i//batch_size + 1}/{(len(text_chunks)-1)//batch_size + 1} ({len(batch)} chunks)")
    docsearch.add_documents(batch)

print("✅ All documents upserted successfully!")