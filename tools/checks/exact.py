def check_case(scenario, prediction, expected):
    return dict(passed=json_equal(prediction, expected))
