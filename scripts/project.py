"""Project CLI. Run commands from the repository root."""
import argparse
from pathlib import Path

from src.data.pipeline import prepare
from src.evaluation.figures import figures
from src.evaluation.protocol import configuration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("--raw", type=Path, default=Path("data/raw"))
    data.add_argument("--output", type=Path, default=Path("data/processed/esci.json"))
    data.add_argument("--translations", type=Path, default=Path("data/esci_translations.json"))
    data.add_argument("--revision", default="main")
    data.add_argument("--seed", type=int, default=42)
    for name in ("run", "rebuild"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("configs/full.json"))
        command.add_argument("--device", choices=("cpu", "cuda", "mps"))
    charts = commands.add_parser("figures")
    charts.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.raw, args.output, args.translations, args.seed, args.revision)["statistics"])
    elif args.command == "figures":
        figures(args.output)
    else:
        from src.evaluation.runner import run

        cfg = configuration(args.config)
        if args.device:
            cfg["device"] = args.device
        run(cfg, index_only=args.command == "rebuild")


if __name__ == "__main__":
    main()
