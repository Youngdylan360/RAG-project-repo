from langgraph.graph import StateGraph, START, END
from typing import Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from .init_rag_process import InitRAGProcess
from typing_extensions import TypedDict, Annotated
from langsmith import traceable
from .config import Settings
from .monitoring import LogStats


class AgentState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str


class Route_models:
    def __init__(self):
        self.settings = Settings.get_settings()
        self.max_retries = self.settings.max_retries
        self.invoke_llm = self.init_agentic_routing()

    def init_agentic_routing(self):
        llm_invoke_response = InitRAGProcess()
        max_retries = self.max_retries

        def get_runtime_settings():
            return Settings.get_settings()

        def invoke_primary_llm(state: AgentState) -> dict:
            settings = get_runtime_settings()
            try:
                if not settings.llm_model:
                    raise ValueError(
                        "Invalid primary model configuration. OR primary model is empty ")

                message = state["message"]
                print("primary model invoke")
                response = llm_invoke_response.primary_llm_bot_personality(
                    message[-1].content)
                print("primary model response", response)
                return {
                    "message": [AIMessage(content=str(response))],
                    "error": None,
                    "retry_count": state.get("retry_count", 0),
                    "model_used": "primary"
                }
            except Exception as e:
                print("primary model failed with:", e)
                return {
                    "message": state.get("message", []),
                    "error": str(e),
                    "retry_count": state.get("retry_count", 0) + 1,
                    "model_used": ""
                }

        def invoke_fall_back_llm(state: AgentState) -> dict:
            settings = get_runtime_settings()
            try:
                if not settings.llm_fallback_model:
                    raise ValueError(
                        "Fall back model not configured OR fall back model is empty")

                message = state["message"]
                response = llm_invoke_response.fallback_llm_bot_personality(
                    message[-1].content)

                print(f"Response from fallback model: {response}")

                return {
                    "message": [AIMessage(content=str(response))],
                    "error": None,
                    "retry_count": state.get("retry_count", 0),
                    "model_used": "fallback"
                }
            except Exception as e:
                print("fallback model failed with:", e)
                return {
                    "message": state.get("message", []),
                    "error": str(e),
                    "retry_count": state.get("retry_count", 0) + 1,
                    "model_used": "fallback"
                }

        def error_handler(state: AgentState) -> dict:
            return {
                "message": [
                    AIMessage(
                        content=(
                            "I'm sorry, I'm having trouble processing your request \n"
                            "right now. Please try again later"
                        )
                    )
                ],
                "error": None,
                "retry_count": state.get("retry_count", 0),
                "model_used": "error_handler"
            }

        def route_after_primary_model(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            elif state.get("retry_count", 0) < max_retries:
                return "fallback"
            else:
                return "error"

        def route_after_fallback_model(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            else:
                print("error was returned")
                return "error"

        def test_graph(state: AgentState):
            print("testing agent state ", state)
            return "done"

        graph = StateGraph(AgentState)

        graph.add_node("process", invoke_primary_llm)
        graph.add_node("fallback", invoke_fall_back_llm)
        graph.add_node("error", error_handler)

        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            route_after_primary_model,
            {
                "done": END,
                "fallback": "fallback",
                "error": "error"
            }
        )

        graph.add_conditional_edges(
            "fallback",
            route_after_fallback_model,
            {
                "done": END,
                "error": "error"
            }
        )

        graph.add_edge("error", END)

        return graph.compile()

    @traceable(name="full chatbot in/out query tracing")
    def invoke_graph(self, user_prompt: str) -> dict:

        response = self.invoke_llm.invoke({
            "message": [HumanMessage(content=user_prompt)],
            "error": None,
            "retry_count": 0,
            "model_used": ""
        })

        return response


if __name__ == "__main__":
    llm_response = Route_models().invoke_graph(
        'what is your return policy and what is the longest duration after which product can be returned ?')

    LogStats().log_data(str(llm_response))
