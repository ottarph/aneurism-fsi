# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Put the repository root, with the modules under test, and the pinned fenicsx_fsi_solver clone in
external/ on the import path, so that ``pytest`` runs from the root without PYTHONPATH. A PYTHONPATH that is
set comes first."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "external" / "fenicsx_fsi_solver" / "src"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.append(str(path))
