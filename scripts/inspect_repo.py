#!/usr/bin/env python3
"""检查仓库基础结构。"""

from af1_repro.data.paths import ProjectPaths


def main() -> None:
    paths = ProjectPaths.discover()
    for name, path in paths.as_dict().items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

