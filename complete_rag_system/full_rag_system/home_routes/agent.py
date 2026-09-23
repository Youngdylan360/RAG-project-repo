from typing import Optional
from typing_extensions import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from .monitoring import LogStats
from .config import Settings


class AgentState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str


class ProductionAgent:

    def __init__(self):
        settings = Settings.get_settings()

        self.primary_llm = None
        if settings.llm_model:
            self.primary_llm = ChatGoogleGenerativeAI(
                model=settings.llm_model,
                google_api_key=settings.google_api_key,
                max_retries=0
            )

        self.fallback_enabled = bool(settings.llm_fallback_model)
        self.fallback_llm = None

        if self.fallback_enabled:
            self.fallback_llm = ChatGoogleGenerativeAI(
                model=settings.llm_fallback_model,
                google_api_key=settings.google_api_key,
                max_retries=0
            )

        self.max_retries = settings.max_retries
        self.graph = self._build_graph()

    def _build_graph(self):

        def process_message(state: AgentState) -> dict:
            try:
                if self.primary_llm is None:
                    raise ValueError(
                        "Primary model is not configured. Falling back to fallback model.")

                response = self.primary_llm.invoke(state["message"])

                return {
                    "message": [response],
                    "error": None,
                    "model_used": "primary"
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": ""
                }

        def try_fallback(state: AgentState) -> dict:
            try:
                if self.fallback_llm is None:
                    raise ValueError("Fallback model is not configured.")

                response = self.fallback_llm.invoke(state["message"])

                return {
                    "message": [response],
                    "error": None,
                    "model_used": "fallback"
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": "fallback"
                }

        def handle_error(state: AgentState) -> dict:

            return {
                "message": [
                    AIMessage(
                        content=(
                            "I'm sorry, I'm having trouble processing your request \n"
                            "right now. Please try again later"
                        )
                    )
                ],
                "model_used": "error_handler"
            }

        def route_after_process(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            elif self.fallback_enabled and self.fallback_llm is not None and state["retry_count"] < self.max_retries:
                return "fallback"
            else:
                return "error"

        def route_after_fallback(state: AgentState) -> str:
            # what we choose to do after model attempt
            if state.get("error") is None:
                return "done"
            else:
                return "error"

        graph = StateGraph(AgentState)

        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            route_after_process,
            {
                "done": END,
                "fallback": "fallback",
                "error": "error"
            }
        )

        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {
                "done": END,
                "error": "error"
            }
        )

        graph.add_edge("error", END)

        return graph.compile()

    @traceable(name="production_agent_invoke")
    def invoke(self, message: str) -> dict:
        # invoke the agent with a prompt and return response in the form return {"response": str, "model_used": str, "error": str }

        result = self.graph.invoke({
            "message": [HumanMessage(content=message)],
            "error": None,
            "retry_count": 0,
            "model_used": ""
        })

        return {
            "response": result["message"][-1].content,
            "model_used": result.get("model_used", "unknow"),
            "error": result.get("error")
        }


llm_response = ProductionAgent().invoke(
    ' Is payment method changing allowed after order placement ?')

LogStats().log_data(str(llm_response))
