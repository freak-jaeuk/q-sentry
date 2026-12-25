"""Q-SENTRY CCTV analytics pipeline (development version).

Data flow:

    ChannelRunner (one thread per channel)
        source -> packet ring -> software decoder (1 thread) -> PTS 5 fps sampler -> resize
        -> FrameTransport
    InferEngine
        frame-age check -> OpenVINO AsyncInferQueue -> adapter decode -> per-channel reorder
        -> per-channel tracker -> result sink (JSONL) and metrics

With ``pipeline.ingest_workers`` = 0 everything runs in one process (InProcTransport). With N > 0
the channel runners run in N ingest worker processes (``ingest/worker.py``) on shared-memory slot
rings, and this process runs the engine on the consumer side (``supervisor.py``, ``app.py``).
Only the clock provider differs between live operation and file input in video-clock mode.
"""

import os as _os
import sys as _sys

# numpy's MADV_HUGEPAGE hint combined with THP defrag=madvise causes direct-compaction stalls
# of 20-60 ms per frame (analysis R-P5). It must be set before numpy is first imported.
_os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

# ``import openvino`` also imports the model converter (openvino.tools.ovc), which sends a usage
# event to Google Analytics on import unless an opt-out file exists in ~/intel/openvino_telemetry.
# The product only loads ready IR files and runs on closed networks, so the converter is
# blocked before OpenVINO is first imported (openvino/__init__ tolerates the ImportError).
if "openvino" not in _sys.modules:
    _sys.modules.setdefault("openvino.tools.ovc", None)

__version__ = "0.1.0.dev0"
