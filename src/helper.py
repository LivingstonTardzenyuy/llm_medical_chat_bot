from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

from typing import List
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings




# Extract text from PDF files.
def load_pdf_files(data):
    loader = DirectoryLoader(
        data,
        glob = "*.pdf",
        loader_cls = PyPDFLoader
    )

    documents = loader.load()
    return documents


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
        Given a list of Document objects, return a new list of Document objects
        containing only 'source' in metadata and the original page_content.
    """
    minimal_docs = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src}
            )
        )
    return minimal_docs


# Function to split the documents into smaller chunks.
def text_split(minimal_docs):
    text_splitter = RecursiveCharacterTextSplitter(
      chunk_size = 800,
      chunk_overlap = 100,
      # length_function = len
    )
    texts = text_splitter.split_documents(minimal_docs)
    return texts



# def download_embeddings():
#     """
#         Download and return the HuggingFace embedding model.
#     """
#     model_name = "sentence-transformers/all-MiniLM-L6-v2"
#     embeddings = HuggingFaceEmbeddings(
#       model_name = model_name,
#       # model_kwargs = {"device": "cuda" if torch.cuda.is_available() else "cpu"}
#     )
#     return embeddings


def download_embeddings():
    """
    Return OpenAI embedding model (no local downloads needed).
    """
    from langchain_openai import OpenAIEmbeddings
    import os
    
    return OpenAIEmbeddings(
        model="text-embedding-ada-002",  # OpenAI's embedding model
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )