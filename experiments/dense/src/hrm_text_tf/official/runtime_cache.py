"""Keep shared-filesystem compiler writes private to each run and worker."""
import hashlib
import os
from pathlib import Path


def configure_runtime_caches(run_dir):
    # Node hostnames need not be unique, and separate jobs reuse global ranks.
    # The resolved output directory is common to a run and unique across jobs.
    identity = hashlib.sha256(str(Path(run_dir).resolve()).encode()).hexdigest()[:20]
    data = Path(os.environ.get("DATA_ROOT", "./data"))
    worker = data / "cache/hrm_official/runtime" / identity / ("rank" + os.environ.get("RANK", "0"))
    for variable, child in (("TRITON_CACHE_DIR", "triton"),
                            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                            ("NUMBA_CACHE_DIR", "numba")):
        path = worker / child
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    return str(worker)
