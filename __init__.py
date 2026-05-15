# -*- coding: utf-8 -*-
"""ComfyUI custom nodes: Seed Fabric 1.0 (VEED Fabric 1.0 via fal)."""

from __future__ import annotations

import os
import sys

_PKG = os.path.dirname(os.path.abspath(__file__))
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from veed_fabric_fal_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
