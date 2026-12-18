def check_case(scenario, prediction, expected):
    try:
        return dict(
            passed=json_equal(
                json.loads(prediction),
                json.loads(expected) if isinstance(expected, str) else expected,
            )
        )
    except ValueError as err:
        return dict(passed=False, error=str(err))
