from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import BaseDocumentCompressor, Document
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(Path(__file__).resolve().parents[1] / ".env" / ".env")
Google_api_key = os.getenv("GOOGLE_API_KEY")


embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001", temperature=0, google_api_key=Google_api_key
)

docs = [
    Document(
        page_content="Product SKU-7742X is our flagship router. It supports  gigabyte speeds and advanced features",
        metadat={'type': 'product'}
    ),
    Document(
        page_content="Error code E_CONN_REFUSED indicates the server and rejected the connection check interner firewall",
        metadat={'type': 'error'}
    ),
    Document(
        page_content="WCAG 2.1 compliance requires all images to have text",
        metadat={'type': 'compliance'}
    )

]

def create_vectorstore(query):
  vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    collection_name="hybrid_test"
  )


  retriever = vectorstore.as_retriever(search_kwargs={
    'k': 3
  })

  bm25_retriever = BM25Retriever.from_documents(
    documents=docs,
    k=3
  )

  ##### combining both search methods with ensemble
  ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, retriever],
    weights=[0.5, 0.5]
  )

  vector_results = retriever.invoke(query)

  for i, dc in enumerate(vector_results):
    preview = dc.page_content + '...'
    print(f"{i + 1}, {preview}")

  return vector_results

create_vectorstore("SKU-7742X products")