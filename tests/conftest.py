"""Put the Hermes checkout and this plugin on sys.path.

The plugin imports ``providers`` and ``agent`` from hermes-agent. Point
HERMES_REPO at a checkout (default: the live one). Third-party deps such as
``openai`` come from that checkout's virtualenv when it exists.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERMES_REPO = Path(os.environ.get("HERMES_REPO", Path.home() / ".hermes" / "hermes-agent"))
PLUGIN_ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent

for path in (HERMES_REPO, PLUGIN_ROOT, TESTS):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

_site = HERMES_REPO / "venv" / "lib"
if _site.is_dir():
    for child in sorted(_site.glob("python*/site-packages")):
        text = str(child)
        if text not in sys.path:
            sys.path.append(text)
