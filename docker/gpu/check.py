"""Check the GPU baseline image package pins without requiring a GPU at build time."""

from importlib.metadata import version

for name, want in {
    "torch": "2.13.0+cu130",
    "vllm": "0.29.0",
    "transformers": "5.10.4",
    "verl": "0.9.1",
    "ray": "2.55.0",
    "fla-core": "0.6.0",
    "transferqueue": "0.1.11",
}.items():
    actual = version(name)
    if actual != want:
        raise RuntimeError(f"{name}: expected {want}, found {actual}")
    print(f"{name}={actual}")
