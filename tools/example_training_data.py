"""Independent training examples and recipes for bundled text tasks."""

import json
import random


def training_examples(stem):
    rng = random.Random(137)
    rows = []

    def text(question, answer):
        rows.append(dict(question=question, answer=answer, split="train"))

    if stem == "Tool-Calling":
        for _ in range(48):
            room = rng.choice(
                [
                    "porch",
                    "office",
                    "bathroom",
                    "attic",
                    "dining room",
                    "garage",
                    "lobby",
                ]
            )
            level = rng.randrange(1, 100)
            text(
                f"Set the {room} lamp to {level} percent. Return a tool call.",
                json.dumps(
                    dict(name="set_light", arguments=dict(room=room, brightness=level))
                ),
            )
        for question in [
            "List the installed lamps.",
            "Show the available lighting devices.",
            "Which rooms have a light?",
            "Read the list of lights.",
            "What lamps can I control?",
            "Display all lamps without modifying settings.",
        ]:
            text(question, json.dumps(dict(name="list_lights", arguments={})))
    elif stem == "Structured-Output":
        for index in range(48):
            count = index + 8
            item = rng.choice(
                [
                    "bolts",
                    "plates",
                    "socks",
                    "batteries",
                    "rulers",
                    "cups",
                    "pins",
                    "wires",
                ]
            )
            text(
                f"Extract item and count as JSON: {count} units of {item}.",
                json.dumps(dict(item=item, count=count)),
            )
    elif stem == "Document-Chat":
        for index in range(40):
            page = index + 8
            minutes = rng.randint(1, 25)
            part = (
                rng.choice(["seal", "roller", "handle", "cover", "pad"])
                + " "
                + chr(65 + index % 12)
            )
            text(
                f"Manual, page {page}: {part} needs {minutes} minutes. How long does {part} need? Cite the page.",
                f"{minutes} minutes (page {page}).",
            )
    elif stem == "Response-Behavior":
        for complaint, question in [
            ("My delivery is overdue.", "What is your tracking number?"),
            (
                "The package has not arrived.",
                "What tracking number appears on your confirmation?",
            ),
            ("The shoes do not fit.", "What size did you receive?"),
            ("The jacket is too large.", "Which size did you order?"),
            ("My item is broken.", "Which part of the item is damaged?"),
            ("My refund is pending.", "When did you request the refund?"),
            ("I need a receipt.", "What is the order number?"),
            ("I need to return a purchase.", "Which item would you like to return?"),
        ]:
            for prefix in ["", "Hello. ", "Please help. ", "Can you help me? "]:
                text(prefix + complaint, question)
    else:
        raise ValueError(f"Unknown text example: {stem}")
    unique = {row["question"]: row for row in rows}
    return list(unique.values()), {}


def recipe(_stem):
    return dict(epochs=4, rank=8, learning_rate=0.0004, batch_size=4, device="auto")
