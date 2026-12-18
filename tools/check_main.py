if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("operation", nargs="?", choices=["check"], default="check")
    for key in ("model", "dataset", "output"):
        parser.add_argument("--" + key, default=SETTINGS[key])
    parser.add_argument("--case", type=int, default=SETTINGS["case"])
    parser.add_argument("--rescore", type=Path)
    settings = dict(SETTINGS, **vars(parser.parse_args()))
    if settings["rescore"]:
        saved = settings["rescore"]
        score_report(
            json.loads(saved.read_text(encoding="utf-8")),
            Path(tempfile.mkdtemp(prefix="rescore-", dir=saved.parent)),
        )
    else:
        benchmark(settings)
