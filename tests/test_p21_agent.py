from indexer.search.agent import plan, retry_terms


def test_agent_keeps_quoted_language_and_constraints():
    literal = plan('When was "மணி 42" mentioned?', "all")
    assert literal.query == "மணி 42" and not literal.correctable
    combined = plan('show "a blue cat" during "arrived"', "all")
    assert (
        combined.phrase == "arrived" and combined.query == "a blue cat" and not combined.correctable
    )
    assert plan('"station" then "train"', "all").then == "train"
    assert plan('What was said before "train"?', "all").direction == "previous"
    assert plan("voice named atlas", "all", True).tool == "track"
    assert plan("Who is holding a lamp?", "all").tool == "clarify"
    assert plan('What did they say after "a" during "b"?', "all").tool == "clarify"
    assert plan('show "blue" during "lantern"', "visual").tool == "clarify"


def test_correction_is_plain_data_not_new_syntax():
    question = "What time did the blue train leave?"
    assert plan(question, "transcript").tool == "caption"
    assert plan(question, "visual").tool == "visual"
    assert retry_terms(question, "train", "departure time") == "departure time"
    assert retry_terms(question, "train", "http://example.org") == "leave"
    assert retry_terms(question, "train", 'show "x" during "y"') == "leave"
    assert retry_terms("red", "red", None) is None
