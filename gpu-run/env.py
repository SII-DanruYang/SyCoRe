"""Check the numerical stack and locate the locked CUDA wheel libraries."""
from importlib.metadata import version
import os
from pathlib import Path
import sysconfig


def experiment_env(root, out, *, cuda):
    env = dict(os.environ, CUPY_CACHE_DIR=str(out / "cupy-cache"))
    # MPI and torchrun settings can be injected by a single-node scheduler.
    # This command evaluates the entire grid on the first visible device.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    locks = [root / "requirements.txt"]
    if cuda:
        locks.append(root / "requirements-cuda.txt")
    for lock in locks:
        for line in lock.read_text().splitlines():
            name, pinned = line.split("==")
            actual = version(name)
            if actual != pinned:
                raise ValueError(f"{name} {actual} differs from {pinned} in {lock.name}")
    if cuda:
        sites = tuple(Path(sysconfig.get_path(key)) / "nvidia" for key in ("platlib", "purelib"))
        components = []
        for name in ("cuda_runtime", "cuda_nvrtc", "cublas"):
            directory = next((site / name for site in sites if (site / name / "lib").is_dir()), None)
            if directory is None:
                raise ValueError(f"Locked CUDA 12.8 wheel component {name} was not found")
            components.append(directory)
        # CuPy uses the matching headers together with the locked libnvrtc.
        env["CUDA_PATH"] = str(components[0])
        paths = [str(component / "lib") for component in components]
        env["LD_LIBRARY_PATH"] = ":".join(paths + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    return env
