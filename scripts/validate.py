#!/usr/bin/env python3
"""验证脚本入口。"""

import sys

from af1_repro.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["validate", *sys.argv[1:]]))
