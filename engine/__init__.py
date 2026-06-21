"""RRT engine package.

Triton kernels, L^n fidelity gate, log-distance friction, and constants loader.
See ``docs/RRT_architecture-specs.md`` for the algorithm specification.

Public entry points:

    from engine.rrt_pure_kernel        import pure_rrt_attention
    from engine.rrt_pure_kernel        import pure_rrt_attention_sparse
    from engine.rrt_pure_kernel_v2     import pure_rrt_attention_sparse_v2
    from engine.rrt_pure_attention     import PureRRTAttention
    from engine.rrt_attention          import LandauerLedger, C_MAX
    from engine.rrt_grassmann          import CausalGrassmannFlow
    from engine.rrt_shadow_report      import _attach_attention_capture
    from engine.model                  import GPT, GPTConfig
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The engine modules use relative imports like `import rrt_attention`. Add the
# engine folder to sys.path so those resolve when imported as `engine.foo`.
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

# The constants loader looks for rrt_substrate_constants.json at import._SUBSTRATE_JSON = _ENGINE_DIR / "rrt_substrate_constants.json"
if _SUBSTRATE_JSON.is_file():
    os.environ.setdefault(
        "RRT_SUBSTRATE_CONSTANTS_PATH", str(_SUBSTRATE_JSON)
    )

__all__ = ["_ENGINE_DIR"]
