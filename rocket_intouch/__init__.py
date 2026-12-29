# SPDX-License-Identifier: BSD-3-Clause
"""Starship-ISS docking with reinforcement learning, on RocketSim. Importing the
package adds the ``docking`` task to RocketSim's registry (``rocketsim.tasks.make``),
without touching RocketSim itself."""
from __future__ import annotations

import sys

from rocketsim import tasks as _tasks

from . import docking as _docking

sys.modules.setdefault("rocketsim.tasks.docking", _docking)
_tasks._REGISTRY.setdefault("docking", ("docking", "DockingTask"))
