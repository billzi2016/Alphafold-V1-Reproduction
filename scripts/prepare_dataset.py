#!/usr/bin/env python3
"""数据集准备脚本入口。"""

import sys

from af1_repro.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["prepare-dataset", *sys.argv[1:]]))
