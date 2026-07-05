from typing import List
from typing_extensions import TypedDict
from langgraph.graph import END, StateGraph, START

from .generator import CodeGenerator


class VerifyState(TypedDict):
    error: str
    messages: List[str]
    generation: str
    iterations: int
    context: str
    question: str
    lang: str
    feedback: str


def build_self_verify_graph(generator: CodeGenerator, max_iterations: int = 3):

    def generate_node(state: VerifyState) -> VerifyState:
        if state["iterations"] == 0:
            print("  [generate] Generating initial code...")
            code = generator.generate(
                state["question"], state["context"], state["lang"],
            )
        else:
            print(f"  [generate] Fixing code (attempt {state['iterations'] + 1})...")
            code = generator.fix(state["generation"], state["feedback"])

        state["generation"] = code
        state["messages"].append(f"assistant: {code}")
        state["iterations"] += 1
        return state

    def audit_node(state: VerifyState) -> VerifyState:
        print("  [audit] Auditing code...")
        is_safe, feedback = generator.audit(state["generation"])

        if is_safe:
            print("  [audit] PASSED")
            state["error"] = "no"
        else:
            print("  [audit] FAILED — issues found")
            state["feedback"] = feedback
            state["messages"].append(f"audit: {feedback}")
            state["error"] = "yes"

        return state

    def should_continue(state: VerifyState) -> str:
        if state["error"] == "no" or state["iterations"] >= max_iterations:
            return "end"
        return "generate"

    workflow = StateGraph(VerifyState)
    workflow.add_node("generate", generate_node)
    workflow.add_node("audit", audit_node)
    workflow.add_edge(START, "generate")
    workflow.add_edge("generate", "audit")
    workflow.add_conditional_edges("audit", should_continue, {
        "end": END,
        "generate": "generate",
    })

    return workflow.compile()


class SelfVerifyingGenerator:
    def __init__(self, generator: CodeGenerator, max_iterations: int = 3):
        self.generator = generator
        self.graph = build_self_verify_graph(generator, max_iterations)

    def generate(self, query: str, context: str, lang: str) -> dict:
        initial_state: VerifyState = {
            "messages": [f"user: {query}"],
            "iterations": 0,
            "error": "",
            "context": context,
            "question": query,
            "lang": lang,
            "generation": "",
            "feedback": "",
        }
        return self.graph.invoke(initial_state)
