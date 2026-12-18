def check_case(scenario, prediction, expected):
    def values(text, pattern):
        return set(re.findall(pattern, text.lower()))

    rules = {}
    answer = prediction.rsplit("?", 1)[-1] if "?" in prediction else prediction
    for key, pattern in [
        ("minutes", r"(\d+)\s*min(?:utes?)?\b"),
        ("page", r"\bpage\s*(\d+)"),
    ]:
        gold = values(expected, pattern)
        if gold:
            rules[key] = (
                values(answer if key == "minutes" else prediction, pattern) == gold
            )
    if rules:
        return dict(passed=all(rules.values()), criteria=rules)
    return dict(passed=json_equal(prediction, expected))
