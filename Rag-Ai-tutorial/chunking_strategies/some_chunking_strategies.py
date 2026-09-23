
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter, CharacterTextSplitter, TokenTextSplitter, MarkdownHeaderTextSplitter, Language)
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
import numpy as np
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from datasets import load_dataset
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env" / ".env")
huggingfacehub_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")


def init_chunking_knowledge_base():
    products_data = load_dataset(
        "Qdrant/hm_ecommerce_products", token=huggingfacehub_api_token)

    product_descriptions = []

    for i, data in enumerate(products_data["train"]):
        if i < 30:
            description = data["text_to_embed"]
            product_descriptions.append(
                f"product description: {description}"
            )
        elif i == 30:
            break

    product_description_data = "\n\n".join(product_descriptions)

    try:
        product_knowledge_base_file = open("product_knowledge_base.txt", "x")
        product_knowledge_base_file.write(product_description_data)
        print("Knowledge base file created successfully.")
    except FileExistsError:
        print("File already exists. Skipping file creation.")


# This chuncking strategy uses recursive chunking

def test_chunking_strategies():
    knowledge_base_path = Path(__file__).resolve(
    ).parent / "product_knowledge_base.txt"

    init_doc = TextLoader(knowledge_base_path)
    knowledge_base = init_doc.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(knowledge_base)

    print(f"Doc original length: {len(knowledge_base)}")
    print(f"Number of chunks created: {len(chunks)}")
    print(f"Chunk size: {[len(chunk.page_content) for chunk in chunks]}")
    print(
        f"Entire chunked content: {[chunk.page_content for chunk in chunks]}")


def overlap_importance():

    knowledge_base = "Buiding Ai RAG systems with langchaing is soo awesome" * 7

    overlaping_splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""],
    )

    without_overlap_splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=0,
        separators=["\n\n", "\n", " ", ""],
    )

    overlap_chunks = overlaping_splitter.split_text(knowledge_base)

    without_overlap_chunks = without_overlap_splitter.split_text(
        knowledge_base)

    print("with overlap chunks: \n")
    print(overlap_chunks)
    print("\n\n\n")
    print("without overlap chunks: \n")
    print(without_overlap_chunks)


# embedding strategies and vector store creation
def basic_embedding_strategy():
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001", temperature=0, google_api_key=os.getenv("GOOGLE_API_KEY"))

    embedding_text = "Buiding Ai RAG systems with langchaing is soo awesome"

    single_embedding = embedding_model.embed_query(embedding_text)

    print("embedding vector: \n")
    print(single_embedding)
    print(f"vector norm:{np.linalg.norm(single_embedding)}")


embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001", temperature=0, google_api_key=os.getenv("GOOGLE_API_KEY")
)


def batch_embedding_strategy():

    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001", temperature=0, google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    text = [
        "Do you accept crypto money transactions?",
        "What is the return policy for online purchases?",
    ]

    batch_embedding = embedding_model.embed_documents(text)

    for i, embedding in enumerate(batch_embedding):
        print(f"Embedding for text {i}: {embedding}")
        print(f"Vector norm for text {i}: {np.linalg.norm(embedding)}")


# trying some similarity search with the embedding model

def similarity_search_example():
    docs = [
        "This is the first document.",
        "Practicing similarity search with embeddings is fun.",
        "Ai agents user RAG systems to provide better responses.",
        "RAG is a powerful approach for building AI agents that can retrieve relevant information from a knowledge base.",
    ]

    query = "How do RAG systems help AI agents?"

    doc_embeddings = embedding_model.embed_documents(docs)
    query_embedding = embedding_model.embed_query(query)

    def cosine_similarity(vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    similarities = [cosine_similarity(
        query_embedding, doc_embedding) for doc_embedding in doc_embeddings]

    ranked_docs = sorted(zip(docs, similarities),
                         key=lambda x: x[1], reverse=True)

    print(f"Query: {query}\n")
    print("Ranked by similarity \n")
    for doc, score in ranked_docs:
        print(f"Document: {doc}\nSimilarity Score: {score}\n")


# trying semantic chuncking

def semantic_chunking_strategy():
    document = """
        The Apex Pro 15 Wireless Ultrabook delivers desktop-grade performance in an ultra-slim 1.2 kg magnesium alloy chassis. Powered by a 14-core processor and 32 GB of LPDDR5 RAM, this laptop effortlessly handles heavy video rendering and multi-threaded compilation. Its 15.6-inch OLED panel features a 120 Hz refresh rate and 100 % DCI-P3 color accuracy, ideal for creative professionals.


        The Apex Active Smartwatch is engineered for extreme athletic tracking. Featuring a titanium casing, Sapphire Crystal display, and dual-frequency GPS, it tracks high-altitude hikes, trail runs, and open-water swims. An integrated biometric sensor array continuously monitors blood oxygen levels, heart rate variability, and sleep recovery metrics across its impressive 14-day battery life.
    """

    init_recursive_chunking = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=['\n\n', '\n', '.', '']
    )

    chunked_text = init_recursive_chunking.split_text(document)

    #

    init_semantic_chunking = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90
    )

    semantic_chunk = init_semantic_chunking.split_text(document)

    print(f"Semantic chunk length: {len(semantic_chunk)}")
    for i, sem_chunk in enumerate(semantic_chunk):
        print(f"\n ---- chunk {i + 1} ({len(sem_chunk)} chars ---)")
        print(sem_chunk + ".....")


if __name__ == "__main__":
    semantic_chunking_strategy()
