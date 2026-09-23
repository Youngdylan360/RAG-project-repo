from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith.run_trees import RunTree
from langsmith import traceable
from pathlib import Path
import os


load_dotenv(Path(__file__).resolve().parents[1] / ".env" / ".env")
google_api_key = os.getenv("GOOGLE_API_KEY")


# langsmith intergration into an existing project
# os.environ["LANGSMITH_TRACING"] = "false"
# os.environ["LANGSMITH_PROJECT"] = "multi-agent-research-system"


@traceable(name="basic_training")
def demo_basic_tracing():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", google_api_key=google_api_key)

    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in one sentence "
    )

    chain = prompt | llm | StrOutputParser()

    print("Basic Tracing Demon: \n")
    print("running chain with langsmith")

    result = chain.invoke(
        {"topic": "what are some common causes of social anxiety"})

    print("Results:", result)


# token budget tracking with python classes
class TokenBudget:
    def __init__(self, max_tokens_per_req: int = 1300):
        self.max_per_req = max_tokens_per_req
        self.usage = {
            "total_input": 0,
            "total_output": 0,
            "requests": 0
        }

    def estimate_token(self, text: str) -> int:
        estimate = int(len(text.split()) * 1.3)
        return estimate

    def check_budget(self, text: str) -> tuple[bool, int]:
        # checks if request is in budgeted tokens
        tokens = self.estimate_token(text)
        return tokens <= self.max_per_req, tokens

    def recorde_usage(self, input_tokens: int, output_tokens: int):
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1


class BudgetedLLM:
    def __init__(self, max_token: int = 1300):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.6-flash",
            temperature=0,
            google_api_key=google_api_key,
        )
        self.budget = TokenBudget(max_tokens_per_req=max_token)

    def invoke(self, query: str) -> str:
        within_budget, token = self.budget.check_budget(query)

        if not within_budget:
            raise ValueError(
                f"Query exceeds token budget: {token} > {self.budget.max_per_req}"
            )

        response = self.llm.invoke(query)
        result = response.content
        if isinstance(result, list):
            result = " ".join(
                block.get("text", "") if isinstance(
                    block, dict) else str(block)
                for block in result
            )
        print("llm:", result)

        output_token = self.budget.estimate_token(result)
        self.budget.recorde_usage(token, output_token)

        return result

    def get_stats(self) -> dict:
        return self.budget.usage

# BudgetedLLM().invoke("Is deep learning superior over machine learning ?")


TokenBudget().estimate_token("product description: 2p Claw Hair clip Accessories Solid Black Dark Black EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.")
