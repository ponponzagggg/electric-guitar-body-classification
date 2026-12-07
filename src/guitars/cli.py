import argparse


def parse_models(parser: argparse.ArgumentParser, names) -> argparse.Namespace:
    parser.add_argument("models", nargs="*", metavar="MODEL", help="any of: " + ", ".join(names) + " (default: all)")
    args = parser.parse_args()
    unknown = sorted(set(args.models) - set(names))
    if unknown:
        parser.error(f"unknown model: {', '.join(unknown)}")
    args.models = args.models or list(names)
    return args
