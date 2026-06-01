#!/usr/bin/env python3
"""训练脚本入口。"""

import sys

from af1_repro.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
