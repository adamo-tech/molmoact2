import hashlib
import uuid
from pathlib import Path

import torch
from lerobot.policies import molmoact2
from runtime import model_storage
from torch._dynamo.utils import counters

SOURCES = [Path(molmoact2.__file__).parent, Path(__file__).parent]
CACHE = model_storage.CACHE_PATH / "molmoact2" / "compile_cache"


def directory():
    paths = sorted(path for source in SOURCES for path in source.rglob("*.py"))
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()[:16]
    return CACHE / torch.cuda.get_device_name() / torch.__version__ / digest


def load():
    for path in directory().glob("*.bin"):
        torch.compiler.load_cache_artifacts(path.read_bytes())


def save_new():
    if counters["inductor"]["fxgraph_cache_miss"]:
        artifacts = torch.compiler.save_cache_artifacts()
        if not artifacts:
            return
        cache_directory = directory()
        cache_directory.mkdir(parents=True, exist_ok=True)
        partial = cache_directory / f"{uuid.uuid4().hex}.partial"
        partial.write_bytes(artifacts[0])
        partial.rename(partial.with_suffix(".bin"))
