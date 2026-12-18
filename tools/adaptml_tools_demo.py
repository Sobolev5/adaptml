from collections.abc import Callable

tools: dict[str, Callable[[], dict]] = {}
aliases: dict[str, str] = {}


def normalize(text: str) -> str:
    return " ".join(text.casefold().strip().rstrip(".!").split())


def tool(*, phrase: str):
    def register(fn):
        key = normalize(phrase)
        if fn.__name__ in tools or key in aliases:
            raise ValueError(f"Duplicate tool or alias: {key}")
        tools[fn.__name__] = fn
        aliases[key] = fn.__name__
        return fn

    return register


@tool(phrase="открой дверь")
def door_open():
    return {"tool": "door_open", "status": "open", "simulated": True}


def dispatch(text: str):
    name = aliases.get(normalize(text))
    return tools[name]() if name else None


if __name__ == "__main__":
    assert dispatch("Открой дверь!")["tool"] == "door_open"
    assert dispatch("не открывай дверь") is None
    print(dispatch("открой дверь"))
