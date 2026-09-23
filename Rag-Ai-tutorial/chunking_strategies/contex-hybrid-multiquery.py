from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever, ParentDocumentRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.storage import InMemoryStore
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os
import logging
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[1] / ".env" / ".env")
google_api_key = os.getenv("GOOGLE_API_KEY")


# loggin_config = logging.basicConfig()
# log = logging.getlogger(
#     "langchian.retrievers.multi_query").setLevel(logging.INFO)

# print(log)
# print(loggin_config)

knowledge_base_path = Path(__file__).resolve(
).parents[1] / "Docs" / "rag_knowledge_base.txt"


def create_vectorestore():
    init_knowledge_base = TextLoader(knowledge_base_path)
    load_doc = init_knowledge_base.load()

    print("loaded doc", load_doc)

    vectorstore = Chroma.from_documents(
        documents=load_doc,
        embedding=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=google_api_key))

    metrics = (vectorstore, load_doc)

    return metrics


def multi_query_retriever():
    vectorestore = create_vectorestore()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", temperature=0, google_api_key=google_api_key)

    retriever = MultiQueryRetriever.from_llm(
        retriever=vectorestore.as_retriever(search_kwargs={"k": 2}), llm=llm
    )

    query = "what do I do when my shipping takes more than 3 days"

    print(f"\n  Incoming query: {query}")

    doc = retriever.invoke(query)

    print("\n retrieval initiated", {len(doc)})

    for i, docs in enumerate(doc):
        print(f"\n this is the search result: {docs.page_content}")


# Rag with sources
def demo_rag_with_sources():

    vectorstore, loaded_data = create_vectorestore()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", temperature=0, google_api_key=google_api_key)

    prompt_template = """
        Answer question based on the context below. Include which sources you used.

        Context:
        {context}

        Question: {question}

        Answer (include source): ""
    """

    def format_doc_with_sources():
        formatted = []

        for i, doc in enumerate(loaded_data):
            source = doc.metadata.get('source', 'unknown')
            formatted.append(f"{i+1} {source} : \n {doc.page_content}")

        return "\n\n".join(formatted)

    rag_chain = (
        {
            "context": retriever | format_doc_with_sources(),
            "question": RunnablePassthrough(),
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    print(f"initing a RAG with sources\n")
    answer = rag_chain.invoke(
        "what are your policies involving products returning")

    print(f"Answer from llm response:", answer)


demo_rag_with_sources()
