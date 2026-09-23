from .config import Settings
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from .monitoring import LogStats
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv
from pathlib import Path
from .agent import ProductionAgent


class InitRAGProcess:
    def __init__(self):
        settings = Settings.get_settings()

        self.primary_embedding_model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
        )

        self.main_llm_chat_model = settings.llm_model
        self.fallback_llm_chat_model = settings.llm_fallback_model
        self.api_key = settings.google_api_key

    def init_vectorstore(self):
        # init_vectorstore = Chroma(
        #     collection_name="first_rag_collection",
        #     embedding_function=self.primary_embedding_model,
        #     persist_directory="./Chunk_embeddings_db"
        # )

        full_doc = self.get_docs_chunk()

        vectorstore = Chroma.from_documents(
            documents=full_doc,
            embedding=self.primary_embedding_model,
            persist_directory="./Chunk_embeddings_db"
        )

        return vectorstore

    def get_docs_chunk(self) -> list[Document]:
        FAQ_doc_path = Path(__file__).resolve(
        ).parents[1] / "home_routes" / "knowledge_base" / "knowledge_base_file.txt"

        product_doc_path = Path(__file__).resolve(
        ).parents[1] / "home_routes" / "knowledge_base" / "product_knowledge_base.txt"

        load = TextLoader(FAQ_doc_path)
        loader = TextLoader(product_doc_path)
        product_doc = loader.load()
        FAQ_doc = load.load()

        for doc in FAQ_doc:
            doc.metadata["source"] = "FAQ"

        for prod in product_doc:
            prod.metadata["source"] = "Product"

        init_chunker = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        )

        FAQ_chunks = init_chunker.split_documents(FAQ_doc)

        product_chunks = init_chunker.split_documents(product_doc)

        full_doc = FAQ_chunks + product_chunks

        return full_doc

    def primary_llm_bot_personality(self, user_prompt: str) -> str:
        vectorstore = self.init_vectorstore()

        retrieved = vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 3})

        chat_llm = ChatGoogleGenerativeAI(
            model=self.main_llm_chat_model,
            google_api_key=self.api_key
        )

        prompt = ChatPromptTemplate.from_template(
            """
                Answer the question based on the following context:
                {context}
        
                Question: {question}
        
                Answer:
                You are a virtual assitant chatbot for Ralph Polo ecommerces clothing and fashion shop.
                Answer questions with a polite and friendly way. If question is completely unrelated to any retrieved contex, answer by saying "Sorry this was not helpful but an here only to assit with questions related to Ralp Polo ecommerce shop" .Try asking a question back to keep the conversation going.

                (include source): ""
                """
        )

        rag = {"context": retrieved, "question": RunnablePassthrough()
               } | prompt | chat_llm | StrOutputParser()

        response = rag.invoke(user_prompt)

        LogStats().log_data(f"This is our response from the llm: {response}")

        return response

    def fallback_llm_bot_personality(self, user_prompt: str) -> str:
        vectorstore = self.init_vectorstore()

        retrieved = vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 3})

        chat_llm = ChatGoogleGenerativeAI(
            model=self.fallback_llm_chat_model,
            google_api_key=self.api_key
        )

        prompt = ChatPromptTemplate.from_template(
            """
                    Answer the question based on the following context:
                    {context}
            
                    Question: {question}
            
                    Answer:
                    You are a virtual assitant chatbot for Ralph Polo ecommerces clothing and fashion shop.
                    Answer questions with a polite and friendly way. If question is completely unrelated to any retrieved contex, answer by saying "Sorry this was not helpful but an here only to assit with questions related to Ralp Polo ecommerce shop. Please let me know if there is any other thing I can help with". Try asking a question back to keep the conversation going.
    
                    (include source): ""
                    """
        )

        rag = {"context": retrieved, "question": RunnablePassthrough()
               } | prompt | chat_llm | StrOutputParser()

        response = rag.invoke(user_prompt)

        LogStats().log_data(f"This is our response from the llm: {response}")

        return response


if __name__ == "__main__":
    InitRAGProcess().fallback_llm_bot_personality(
        "Yeah the sweatshirt is for a 21 month old baby ??")
