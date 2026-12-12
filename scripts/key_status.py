"""Report whether the Stage 19 API key and spend cap are set. Prints "set" or "missing", never a value.

python scripts/key_status.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):  # runs as `python scripts/key_status.py`, no PYTHONPATH needed
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from s19 import env  # noqa: E402


def main(argv: list[str], root: Path = ROOT) -> int:
    env.load_dotenv(root / ".env")
    key = env.status(env.KEY_NAME)
    print(f"{env.KEY_NAME}: {key}")
    print(f"{env.CAP_NAME}: ${env.api_cap_usd():.2f} (script cap; the console limit is the hard stop)")
    return 0 if key == "set" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
