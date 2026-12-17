from langgraph.graph import END, START, StateGraph
from app.agent.state import AgentState
from app.agent.nodes import (
    retrieve_node,
    grade_node,
    rewrite_node,
    answer_node,
    route_after_grading,
)


def build_agent_graph():
    """Build the LangGraph workflow for the Brand Q&A Agent."""
    # Initialize the state graph with the AgentState schema
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("answer", answer_node)

    # Define workflow edges
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade")

    # Conditional routing after grading
    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {
            "answer": "answer",
            "rewrite": "rewrite",
        },
    )

    # Retry retrieval after rewriting
    workflow.add_edge("rewrite", "retrieve")

    # Finish after generating the answer
    workflow.add_edge("answer", END)

    return workflow.compile()


brand_qa_graph = build_agent_graph()