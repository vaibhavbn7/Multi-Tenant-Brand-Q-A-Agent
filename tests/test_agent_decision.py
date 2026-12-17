from app.agent.nodes import route_after_grading

def test_agent_decision_logic():
    # Case 1: Relevant chunks found -> answer.
    state = {
        "relevant_chunks": ["Relevant Apple information"],
        "retry_count": 0,
    }
    assert route_after_grading(state) == "answer"

    # Case 2: No relevant chunks, retry available -> rewrite.
    state = {
        "relevant_chunks": [],
        "retry_count": 0,
    }
    assert route_after_grading(state) == "rewrite"

    # Case 3: No relevant chunks after retry -> answer node
    # handles the not-found response.
    state = {
        "relevant_chunks": [],
        "retry_count": 1,
    }
    assert route_after_grading(state) == "answer"