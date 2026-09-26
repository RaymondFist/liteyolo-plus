# -*- coding: utf-8 -*-
"""
Register the custom modules with ultralytics so a model yaml can instantiate
them by class name.

ultralytics' tasks.py resolves module names from the yaml through a `globals`
injection. To make `LightAttention`, `C2fDW` and the comparison modules
`CoordAtt`/`CBAM` resolvable, they are inserted into the ultralytics.nn.modules
namespace, so ensure_registered() must run before any YOLO(yaml) construction.
"""
from ultralytics.nn import modules as nn_modules

from .light_attention import LightAttention
from .c2f_dw import C2fDW, BottleneckDW, DWConvUnit
from .coord_att import CoordAtt
from .cbam import CBAM

_REG_NAMES = ("LightAttention", "C2fDW", "BottleneckDW", "DWConvUnit", "CoordAtt", "CBAM")

_registered = False


def ensure_registered():
    """Attach the custom classes to the ultralytics.nn.modules namespace (idempotent)."""
    global _registered
    if _registered:
        return
    for name in _REG_NAMES:
        setattr(nn_modules, name, globals()[name])
    # some ultralytics versions resolve names from __all__ or nn.tasks; registering
    # explicitly is safer
    try:
        from ultralytics.nn import tasks
        for name in _REG_NAMES:
            if name not in vars(tasks):
                setattr(tasks, name, globals()[name])
    except Exception:
        pass
    _registered = True


# register on import so no caller has to remember to
ensure_registered()