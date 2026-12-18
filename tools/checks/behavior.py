def check_case(scenario, prediction, expected):
    return dict(
        passed=None,
        short=len(prediction.split()) <= 25,
        one_question=prediction.count("?") == 1,
        review="Human review: is the question relevant to the request?",
    )
