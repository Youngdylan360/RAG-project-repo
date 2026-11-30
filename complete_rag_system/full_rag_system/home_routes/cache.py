
# import django
# import hashlib
# import time
# from typing import Optional
# import os
# os.environ.setdefault("DJANGO_SETTINGS_MODULE", "full_rag_system.settings")

# django.setup()


# def query_user_prompts():
#     from home_routes.models import user_prompts

#     all_prompts = user_prompts.objects.filter(
#         prompt_id_id="7913b3f738b94f59abee851d86f3c5c1")

#     for prompt in all_prompts:
#         print(
#             f"This all the user prompt from the given {prompt.prompt_id}: \n {prompt.user_prompt}\n")

#     return


# query_user_prompts()


from langchain_ollama import OllamaEmbeddings
from chatbot.config import Settings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Caching:
    def __int__(self):
        self.settings = Settings()
        self.embeddings = OllamaEmbeddings(
            model=self.settings.embedding_model,
        )

    def chunk_cache_data(self):
        data = [
            {
                "id": "cache_001",
                "user_prompt": "What is the name of your company?",
                "llm_response": "Our company is West Coast Roofing.",
                "category": "company_identity",
                "cacheable": True
            },
            {
                "id": "cache_002",
                "user_prompt": "Can you tell me about West Coast Roofing?",
                "llm_response": "West Coast Roofing is a roofing company serving residential and commercial customers in Los Angeles and selected surrounding communities. Our services include roof repairs, roof replacement, new roof installation, inspections, and other roofing-related services.",
                "category": "company_overview",
                "cacheable": True
            },
            {
                "id": "cache_003",
                "user_prompt": "Where is West Coast Roofing located?",
                "llm_response": "West Coast Roofing is located at 1847 Sunset Blvd, Los Angeles, CA 90026.",
                "category": "contact_information",
                "cacheable": True
            },
            {
                "id": "cache_004",
                "user_prompt": "What is your company's phone number?",
                "llm_response": "You can contact West Coast Roofing at (323) 555-0148.",
                "category": "contact_information",
                "cacheable": True
            },
            {
                "id": "cache_005",
                "user_prompt": "What is your email address?",
                "llm_response": "You can email West Coast Roofing at info@westcoastroofing.com.",
                "category": "contact_information",
                "cacheable": True
            },
            {
                "id": "cache_006",
                "user_prompt": "What are your business hours?",
                "llm_response": "West Coast Roofing is open Monday through Saturday, from 7:00 AM to 7:00 PM.",
                "category": "business_hours",
                "cacheable": True
            },
            {
                "id": "cache_007",
                "user_prompt": "What days are you open?",
                "llm_response": "West Coast Roofing is open Monday through Saturday.",
                "category": "business_hours",
                "cacheable": True
            },
            {
                "id": "cache_008",
                "user_prompt": "What time do you open?",
                "llm_response": "West Coast Roofing opens at 7:00 AM, Monday through Saturday.",
                "category": "business_hours",
                "cacheable": True
            },
            {
                "id": "cache_009",
                "user_prompt": "What time do you close?",
                "llm_response": "West Coast Roofing closes at 7:00 PM, Monday through Saturday.",
                "category": "business_hours",
                "cacheable": True
            },
            {
                "id": "cache_010",
                "user_prompt": "Which cities and communities do you serve?",
                "llm_response": "West Coast Roofing serves Los Angeles, Hollywood, Silver Lake, Echo Park, Los Feliz, Glendale, Pasadena, Burbank, Santa Monica, and Culver City.",
                "category": "service_areas",
                "cacheable": True
            },
            {
                "id": "cache_011",
                "user_prompt": "Do you serve Pasadena?",
                "llm_response": "Yes. Pasadena is one of the communities served by West Coast Roofing.",
                "category": "service_areas",
                "cacheable": True
            },
            {
                "id": "cache_012",
                "user_prompt": "Do you provide roofing services in Los Angeles?",
                "llm_response": "Yes. West Coast Roofing serves Los Angeles, California.",
                "category": "service_areas",
                "cacheable": True
            },
            {
                "id": "cache_013",
                "user_prompt": "What roofing services do you offer?",
                "llm_response": "West Coast Roofing offers roof repairs, residential roof replacement, new roof installation, roof inspections, storm damage assessments, emergency roof repair, commercial roofing, gutter installation and replacement, and skylight services.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_014",
                "user_prompt": "Do you repair roofs?",
                "llm_response": "Yes. West Coast Roofing provides roof repair services. The appropriate repair depends on the roof's condition and the problem identified.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_015",
                "user_prompt": "Do you replace old roofs?",
                "llm_response": "Yes. West Coast Roofing offers roof replacement for existing properties. An assessment can help determine whether replacement or repair is appropriate.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_016",
                "user_prompt": "Do you install roofs on new buildings?",
                "llm_response": "Yes. West Coast Roofing offers new roof installation for newly constructed properties.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_017",
                "user_prompt": "Can I request a roof inspection?",
                "llm_response": "Yes. West Coast Roofing offers roof inspections to assess roof conditions and identify potential issues. You can contact the company at (323) 555-0148 or info@westcoastroofing.com to ask about arranging an inspection.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_018",
                "user_prompt": "Do you work on commercial properties?",
                "llm_response": "Yes. West Coast Roofing offers commercial roofing services.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_019",
                "user_prompt": "Do you install or replace gutters?",
                "llm_response": "Yes. West Coast Roofing offers gutter installation and replacement services.",
                "category": "general_services",
                "cacheable": True
            },
            {
                "id": "cache_020",
                "user_prompt": "How can I contact your team?",
                "llm_response": "You can contact West Coast Roofing by phone at (323) 555-0148 or by email at info@westcoastroofing.com. The office is open Monday through Saturday, from 7:00 AM to 7:00 PM.",
                "category": "contact_information",
                "cacheable": True
            }
        ]

        full_doc = []

        for doc in data:
            page_content = f"""""
        "user_prompt" : {doc["user_prompt"]} \n
        "llm_response" : {doc["llm_response"]}
      """

            metadata = {
                "id": doc["id"],
                "category": doc["category"],
                "cacheable": doc["cacheable"]
            }

            json_doc = Document(page_content=page_content, metadata=metadata)
            full_doc.append(json_doc)

        # for doc_item in full_doc:
        #   print(f"This is the doc content: {doc_item.page_content}")
        #   print(f"This is the metadata for each doc: {doc_item.metadata}")

        init_chunker = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80
        )

        chunk_docs = init_chunker.split_text(full_doc)

        return chunk_docs

    def embed_cache_data(self):
        chunks = self.chunk_cache_data()


if __name__ == "__main__":
    Caching().chunk_cache_data()
