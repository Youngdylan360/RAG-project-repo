from datasets import load_dataset
import os
from dotenv import load_dotenv
from pathlib import Path


try_path = Path(Path(__file__).resolve().parents[1] / "home_routes" / ".env")
load_dotenv(try_path)

hugging_face_api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN")


def prep_knowledge_base_doc():

    get_doc = load_dataset(
        "Venkatrajan247/ecommerce-customer-support-conversations", token=hugging_face_api_key)

    doc = get_doc["train"]

    full_doc = []

    for i, dc in enumerate(doc):
        message = dc['messages']
        for speech in message:
            if speech['role'] == 'user':
                user_question = speech['content']
                full_doc.append(f"user question: \n {user_question} \n")
            elif speech['role'] == 'assistant':
                assisatants_res = speech['content']
                full_doc.append(f"Assistant answer: \n {assisatants_res} \n")

    # print("this is our full doc knowledge base", ''.join(full_doc))

    try:
        knowledge_base_file = open("knowledge_base_file.txt", "x")
        knowledge_base_file.write(''.join(full_doc))
        print("doc creation was successfull")
    except FileExistsError as e:
        print("there was an error exicuting this file", e)


# if __name__ == "__main__":
#     prep_knowledge_base_doc()
