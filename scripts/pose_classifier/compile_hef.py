#!/usr/bin/env python3
"""Step 3 (inside the Hailo Dataflow Compiler container on the training PC):
ONNX -> .hef for the Hailo-8, with the quantised model checked on the test days.

Compiler version: Dataflow Compiler 3.30.0, the container that built
dogpose_14 and dogdetector_14 (both carry "3.30.0" in their headers and run
on the robot's HailoRT 4.21.0). Decided by Morgan, 2026-12-27. The script
stops on any other version unless --any-compiler is given.

Usage (inside the container, the work folder mounted at /app):
  python /app/compile_hef.py --onnx /app/pose_run1/pose_cls.onnx --data /app/pose_ds --out /app/pose_run1
Writes: pose_cls.har, pose_cls.hef, quantised_report.txt
"""
import argparse
from pathlib import Path

import numpy as np

from common import CLASSES, IMG, MEAN_255, STD_255


def load_split(root):
    import cv2
    xs, ys = [], []
    for ci, c in enumerate(CLASSES):
        for p in sorted((root / c).glob("*.jpg")):
            xs.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)); ys.append(ci)
    return np.stack(xs).astype(np.float32), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", required=True, help="folder written by prepare_dataset.py (calib.npy, test/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="pose_cls")
    ap.add_argument("--any-compiler", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)

    import hailo_sdk_client
    from hailo_sdk_client import ClientRunner, InferenceContext
    print("Dataflow Compiler", hailo_sdk_client.__version__)
    if not hailo_sdk_client.__version__.startswith("3.30.") and not a.any_compiler:
        raise SystemExit("Expected Dataflow Compiler 3.30.x (the one that built dogpose_14). "
                         "Use that container, or pass --any-compiler if Morgan has agreed another version.")

    runner = ClientRunner(hw_arch="hailo8")
    runner.translate_onnx_model(a.onnx, a.name, start_node_names=["input"], end_node_names=["logits"],
                                net_input_shapes={"input": [1, 3, IMG, IMG]})
    # Normalisation goes inside the model, so the robot feeds plain uint8 RGB.
    runner.load_model_script(f"normalization1 = normalization({MEAN_255}, {STD_255})\n")
    calib = np.load(Path(a.data) / "calib.npy").astype(np.float32)          # N x 224 x 224 x 3, RGB 0-255
    print("calibration crops:", calib.shape)
    runner.optimize(calib)
    runner.save_har(str(out / f"{a.name}.har"))

    # Quantised model on the test days (emulator, no chip needed).
    x, y = load_split(Path(a.data) / "test")
    lines = []
    for label, ctx_kind in (("float model", InferenceContext.SDK_FP_OPTIMIZED), ("QUANTISED model", InferenceContext.SDK_QUANTIZED)):
        with runner.infer_context(ctx_kind) as ctx:
            pred = np.asarray(runner.infer(ctx, x)).reshape(len(x), -1).argmax(1)
        m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for t, q in zip(y, pred):
            m[t, q] += 1
        lines.append(f"{label}: accuracy {np.trace(m) / max(m.sum(), 1):.3f} on {m.sum()} test crops")
        lines += [f"  {c:6}" + "".join(f"{v:>7}" for v in m[i]) for i, c in enumerate(CLASSES)]
    report = "\n".join(lines)
    print(report)
    (out / "quantised_report.txt").write_text(report)

    hef = runner.compile()
    (out / f"{a.name}.hef").write_bytes(hef)
    print("wrote", out / f"{a.name}.hef")


if __name__ == "__main__":
    main()
