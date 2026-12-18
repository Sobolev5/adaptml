"""Decorator-based tool registry for the AdaptML smart-home example."""

import copy
import json
import re
import sys

TOOLS = {}
ROOMS = {"кухня": "kitchen", "прихожая": "hall"}


def tool(function):
    TOOLS[function.__name__] = function
    return function


@tool
def door_open(state):
    state["door_open"] = True


@tool
def door_close(state):
    state["door_open"] = False


@tool
def light_set(state, room, on):
    if room not in ROOMS.values() or type(on) is not bool:
        raise ValueError("Укажите комнату и состояние света")
    state["lights"][room] = on


def door(opened):
    return {"name": "door_open" if opened else "door_close", "args": {}}


def propose(text):
    phrase = " ".join(text.lower().replace("ё", "е").split()).strip(" .!?")
    phrase = re.sub(r"(?:^пожалуйста,?\s+|,?\s+пожалуйста$)", "", phrase)
    if re.fullmatch(r"(?:открой|откройте|открыть) (?:входную )?дверь", phrase):
        return door(True)
    if re.fullmatch(r"(?:закрой|закройте|закрыть) (?:входную )?дверь", phrase):
        return door(False)
    light = re.fullmatch(
        r"(включи|включить|выключи|выключить|зажги|погаси) свет(?: (?:в|на) (кухне|прихожей))?",
        phrase,
    )
    if light:
        verb, room = light.groups()
        if room is None:
            raise ValueError("Где изменить свет: на кухне или в прихожей?")
        return {
            "name": "light_set",
            "args": {
                "room": "kitchen" if room == "кухне" else "hall",
                "on": verb in ("включи", "включить", "зажги"),
            },
        }
    raise ValueError(
        "Команда не распознана. Попробуйте «открой дверь» или «выключи свет на кухне»."
    )


def step(state, call):
    name = call["name"]
    function = TOOLS.get(name)
    if function is None:
        raise ValueError(f"Инструмент {name} не зарегистрирован")
    after = copy.deepcopy(state)
    function(after, **call["args"])
    return {"call": call, "before": state, "after": after}


def main(request):
    if request["operation"] == "preview":
        return {
            "call": propose(request["text"]),
            "before": request["state"],
            "after": None,
        }
    if request["operation"] == "execute":
        return step(request["state"], request["call"])
    raise ValueError("Неизвестный шаг симулятора")


if __name__ == "__main__":
    try:
        request = json.loads(sys.stdin.buffer.readline().decode("utf-8"))
        response = {"trace": main(request)}
    except (ValueError, KeyError, TypeError) as error:
        response = {"error": str(error)}
    sys.stdout.write(json.dumps(response, ensure_ascii=True))
