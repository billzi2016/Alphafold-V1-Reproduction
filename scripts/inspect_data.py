#!/usr/bin/env python3
"""检查数据库配置与路径是否存在。"""

import argparse

from af1_repro.config import load_yaml_config
from af1_repro.data.validators import validate_database_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml_config(args.config)
    result = validate_database_config(config)
    for item in result:
        print(item)


if __name__ == "__main__":
    main()
