"""Command-line interface: train, predict, gradcam.

Usage:
    python -m imageclf.cli train   --config configs/task1.yaml
    python -m imageclf.cli predict --config configs/task1.yaml
    python -m imageclf.cli gradcam --config configs/task1.yaml
    python -m imageclf.cli all     --config configs/task1.yaml
"""

from __future__ import annotations

import argparse

from .config import Config
from .explain import run_gradcam
from .predict import predict
from .train import train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="imageclf")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "predict", "gradcam", "all"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="path to a YAML config")

    args = parser.parse_args(argv)
    cfg = Config.from_yaml(args.config)

    if args.command == "train":
        train(cfg)
    elif args.command == "predict":
        predict(cfg)
    elif args.command == "gradcam":
        run_gradcam(cfg)
    elif args.command == "all":
        train(cfg)
        predict(cfg)
        run_gradcam(cfg)


if __name__ == "__main__":
    main()
