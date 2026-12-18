"""Import into Tool Studio to try Connected mode without network or hardware."""


def read_temperature(room: str):
    """Read the demonstration temperature for the requested room."""
    return {"room": room, "celsius": 21, "source": "local Python demo"}
