#!/usr/bin/env python3
"""Run the branch's default judge, or select it with an initial 'api' or 'codex'."""

import sys

from default_backend import DEFAULT_BACKEND


def main():
    backend = DEFAULT_BACKEND
    if len(sys.argv) > 1 and sys.argv[1] in {"api", "codex"}:
        backend = sys.argv.pop(1)

    if backend == "api":
        from api_eval import cli as run
    elif backend == "codex":
        from codex_eval import cli as run
    else:
        raise ValueError(f"Unknown scoring backend: {backend!r}")
    run()


if __name__ == "__main__":
    main()
