"""Offline packaging of the optional reference line model for the native Mac runtime."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import coremltools as ct
import numpy as np
import torch


def checked_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} differs from the documented upstream revision")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", type=Path, help="Informative Drawings model.py")
    parser.add_argument("weights", type=Path, help="Fine sk_model.pth from lllyasviel/Annotators")
    parser.add_argument("out", type=Path, help="New ReferenceLine.mlpackage")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose an unused output package path")
    checked_file(args.architecture, "b5767c84166752f5f6185d4a65b3be3c1524bfaf0c524172b7636afe1a42e4f3")
    checked_file(args.weights, "c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6")
    spec = importlib.util.spec_from_file_location("informative_drawings", args.architecture)
    architecture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(architecture)
    model = architecture.Generator(3, 1, 3)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        traced = torch.jit.trace(model, torch.zeros((1, 3, 64, 64)), check_trace=False)
    package = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS13,
                         inputs=[ct.TensorType(name="image", shape=(1, 3, 896, 512), dtype=np.float32)],
                         outputs=[ct.TensorType(name="line", dtype=np.float32)],
                         compute_precision=ct.precision.FLOAT16)
    package.short_description = "Informative Drawings fine line detector, sk_model.pth."
    package.save(str(args.out))


if __name__ == "__main__":
    main()
