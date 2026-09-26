# -*- coding: utf-8 -*-
"""Custom model modules for LiteYOLO+. Importing this package registers them."""
from .light_attention import LightAttention
from .c2f_dw import C2fDW, BottleneckDW, DWConvUnit
from .coord_att import CoordAtt
from .cbam import CBAM
from .registry import ensure_registered
ensure_registered()