"""Copilot graph with an optional LangGraph compiler.

The deterministic ``invoke`` path works without LangGraph.  ``compile_langgraph``
builds the same classify -> respond workflow when the optional AI extra is installed.
"""

from factorypulse.copilot import Copilot


class CopilotGraph:
    def __init__(self, storage):
        self.copilot = Copilot.from_env(storage)

    def invoke(self, message: str, machine_id=None, create_work_order=False):
        return self.copilot.answer(message, machine_id, create_work_order)

    def compile_langgraph(self):
        try:
            from langgraph.graph import END, StateGraph
        except ImportError as exc:
            raise RuntimeError("LangGraph is optional; install requirements-ai.txt") from exc

        def classify(state):
            return {"intent": self.copilot.classify_intent(state["message"])}

        def respond(state):
            result = self.copilot.answer(
                state["message"], state.get("machine_id"), state.get("create_work_order", False)
            )
            return {"result": result}

        builder = StateGraph(dict)
        builder.add_node("classify", classify)
        builder.add_node("respond", respond)
        builder.set_entry_point("classify")
        builder.add_edge("classify", "respond")
        builder.add_edge("respond", END)
        return builder.compile()
