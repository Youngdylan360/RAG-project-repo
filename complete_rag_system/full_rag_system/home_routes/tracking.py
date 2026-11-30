import os
import time
from .agentic_routing import Route_models
import django
from rest_framework import response
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "full_rag_system.settings")
django.setup()


class TokenBudget:
    def __init__(self, max_tokens_per_req: int = 450):
        self.max_per_req = max_tokens_per_req
        self.init_llm = Route_models()

    def estimate_token(self, text: str) -> int:
        estimate = int(len(text.split()) * 1.3)
        return estimate

    def check_budget(self, text: str) -> tuple[bool, int]:
        tokens = self.estimate_token(text)
        return tokens <= self.max_per_req, tokens

    def llm_invoke_time(self, query: str) -> tuple:
        start = time.perf_counter()
        response = self.init_llm.invoke_graph(query)
        end = time.perf_counter()
        latency = round((end - start))
        return (latency, response)

    def recorde_usage(self, *args):
        from .models import metrics
        id, token_in, token_out, latency, model_used, retry_count = args
        metrics.objects.create(metrics_id_id=id, token_input=token_in, token_output=token_out,
                               latency=latency, model_used=model_used, retry_count=retry_count)


class BudgetedLLM:
    def __init__(self, max_token: int = 450):
        self.budget = TokenBudget(max_tokens_per_req=max_token)
        self.max_prompt = "Max prompt length exceeded"
        self.within_limit = "Prompt within limit"
        self.absent_in_context = ['currently not available', 'Sorry but as of now we don\'t offer any discount on any of our packages.',
                                  'Sorry this was not helpful but am here only to assit with questions related to Ralp Polo ecommerce shop. Please let me know if there is any other thing I can help with', 'Sorry']

    def invoke(self, query: str, id: str) -> str | None:
        from .models import token_abuse, knowledge_base_absent, user_prompts

        within_budget, token = self.budget.check_budget(query)

        if not within_budget:
            try:
                count = token_abuse.objects.filter(abuse_id_id=id).last()
                abuse_sum = count.abuse_count + 1
                token_abuse.objects.create(
                    abuse_id_id=id, prompt=query, abuse_count=abuse_sum, token_count=token)
            except Exception as e:
                abuse_data = token_abuse.objects.create(
                    abuse_id_id=id, prompt=query, abuse_count=1, token_count=1)

            return self.max_prompt

        latency, response = self.budget.llm_invoke_time(query)
        res_text = response["message"][1].content
        errors = response["error"]
        retry_count = response["retry_count"]
        model_used = response["model_used"]
        if not errors:
            errors = "None"

        for context in self.absent_in_context:
            if context in res_text:
                save_absent_data = knowledge_base_absent.objects.create(
                    absent_id_id=id, prompt=query, llm_response=res_text)

                output_token = self.budget.estimate_token(res_text)
                self.budget.recorde_usage(
                    id, token, output_token, latency, model_used, retry_count)
                return res_text

        try:
            latest_prompt = user_prompts.objects.filter(prompt_id_id=id).last()
            sum_requests = latest_prompt.total_request + 1
            save_complete_prompt = user_prompts.objects.create(
                prompt_id_id=id, status=True, user_prompt=query, injectors="None", errors=errors, llm_response=res_text, total_request=sum_requests)
        except Exception as e:
            save_complete_prompt = user_prompts.objects.create(
                prompt_id_id=id, status=True, user_prompt=query, injectors="None", errors=errors, llm_response=res_text, total_request=1)

        output_token = self.budget.estimate_token(res_text)
        self.budget.recorde_usage(
            id, token, output_token, latency, model_used, retry_count)

        print(f"this is the response from our llm: \n\n {res_text}")

        return res_text


if __name__ == "__main__":
    BudgetedLLM().invoke(
        "How do I sign up with you guys ?",
        "7913b3f738b94f59abee851d86f3c5c1",
    )
