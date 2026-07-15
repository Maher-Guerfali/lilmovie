"""Make `import studio` work when scripts run from a plain checkout
(without `pip install -e backend`)."""

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
