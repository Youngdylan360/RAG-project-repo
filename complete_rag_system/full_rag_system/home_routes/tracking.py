import os
import django
from rest_framework import response
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "full_rag_system.settings")
django.setup()


class TokenBudget:
    def __init__(self, max_tokens_per_req: int = 450):
        self.max_per_req = max_tokens_per_req
        self.usage = {
            "total_input": 0,
            "total_output": 0,
            "requests": 0,
        }

    def estimate_token(self, text: str) -> int:
        estimate = int(len(text.split()) * 1.3)
        return estimate

    def check_budget(self, text: str) -> tuple[bool, int]:
        tokens = self.estimate_token(text)
        return tokens <= self.max_per_req, tokens

    def recorde_usage(self, input_tokens: int, output_tokens: int):
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1


class BudgetedLLM:
    def __init__(self, max_token: int = 450):
        self.budget = TokenBudget(max_tokens_per_req=max_token)
        self.max_prompt = "Max prompt length exceeded"
        self.within_limit = "Prompt within limit"

    def invoke(self, query: str, id: str) -> str | None:
        from .models import token_abuse

        within_budget, token = self.budget.check_budget(query)

        if not within_budget:
            try:
                count = token_abuse.objects.filter(abuse_id_id=id).last()
                token_sum = count.token_count + 1
                abuse_sum = count.abuse_count + 1
                token_abuse.objects.create(
                    abuse_id_id=id, prompt=query, abuse_count=abuse_sum, token_count=token_sum)
            except Exception as e:
                abuse_data = token_abuse.objects.create(
                    abuse_id_id=id, prompt=query, abuse_count=1, token_count=1)

            return self.max_prompt

        print("Prompt token value still within limit", token)
        output_token = self.budget.estimate_token(query)
        self.budget.recorde_usage(token, output_token)
        return

    def get_stats(self) -> dict:
        return self.budget.usage


if __name__ == "__main__":
    BudgetedLLM().invoke(
        "product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5 cm.product description: 2p Claw Hair clip Accessories Transparent Greyish Beige Dark Mole EQ & Special Collections Ladies Accessories Ladieswear Womens Small accessories Accessories Plastic hair claws. Width 3.5.",
        "7913b3f738b94f59abee851d86f3c5c1",
    )
