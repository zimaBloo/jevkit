"""``python -m jevkit``: the same command line as the ``jevkit`` script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
