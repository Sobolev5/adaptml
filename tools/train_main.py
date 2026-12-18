if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "operation",
        nargs="?",
        choices=["train", "validate", "evaluate", "export", "preview"],
        default=SETTINGS["operation"],
    )
    for key in ("model", "dataset", "output"):
        parser.add_argument("--" + key, default=SETTINGS[key])
    settings = dict(SETTINGS, **vars(parser.parse_args()))
    if settings["operation"] == "preview":
        preview_dataset(settings)
    else:
        workflow(settings)
