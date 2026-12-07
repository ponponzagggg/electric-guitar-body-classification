import json

from guitars.split import build, save


def main() -> None:
    rows, summary = build()
    save(rows, summary)
    print(json.dumps({key: summary[key] for key in ("kept", "splits", "holdout_id")}, indent=2))


if __name__ == "__main__":
    main()
