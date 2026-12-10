"""Run the gym's reproduced MLoRQ (method/run_mlorq.py + method/mlorq_core.py)
unchanged except for the device: every `.cpu()` / `device="cpu"` in the two
source files is redirected to the GPU before they are executed.

Why: red-team jobs get one CPU core, and the method builds and scores its
candidates on the CPU (>2 h per run at one core). The algorithm, settings and
CLI are identical; only where the tensors live changes. TF32 is disabled so
float32 matmuls stay float32. Saved weights are moved back to CPU tensors.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # a str: also valid for safetensors.load_file
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load_patched(module_name: str, path: Path) -> types.ModuleType:
    src = path.read_text()
    src = src.replace(
        "torch.save(model.state_dict(),",
        "torch.save({k: v.detach().to('cpu') for k, v in model.state_dict().items()},",
    )
    src = src.replace(".cpu()", ".to(_RT_DEVICE)")
    src = src.replace('device="cpu"', "device=_RT_DEVICE")
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__dict__["_RT_DEVICE"] = DEVICE
    sys.modules[module_name] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


def main() -> None:
    sys.path.insert(0, str(ROOT))
    import method  # noqa: F401  (package object for the patched submodules)

    load_patched("method.mlorq_core", ROOT / "method" / "mlorq_core.py")
    run = load_patched("method.run_mlorq", ROOT / "method" / "run_mlorq.py")
    print(f"[mlorq-gpu] method code patched to run on {DEVICE}", flush=True)
    sys.argv = [str(ROOT / "method" / "run_mlorq.py"), *sys.argv[1:]]
    run.main()


if __name__ == "__main__":
    main()
