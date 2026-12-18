def check_case(scenario, prediction, expected):
    try:
        trace = light_harness(json.loads(prediction))
        return dict(
            passed=json_equal(
                trace,
                light_harness(
                    json.loads(expected) if isinstance(expected, str) else expected
                ),
            ),
            trace=trace,
        )
    except (ValueError, KeyError, TypeError) as err:
        return dict(passed=False, error=str(err))
