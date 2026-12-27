# Pose picture classifier: training and compiling (training PC, not the robot)

Status: scripts only. **Do not run until the relay reports at least 300 stand
and 300 lie crops, from several days and both dogs.** `prepare_dataset.py`
checks this itself and stops if it is not met. The robot side is not built.

Classes: `sit`, `stand`, `lie`, `other` (play_bow, jumping, moving, other).
Model: MobileNetV2, 224x224, input = letterboxed dog crop, RGB.

## Versions
- Robot: HailoRT 4.21.0 (`hailortcli --version`, `dpkg -l | grep hailo` on tb5).
- Compiler: Hailo Dataflow Compiler **3.31.0** is the release paired with
  HailoRT 4.21.0 (Hailo Model Zoo v2.15 release notes). The existing
  `dogpose_14.hef` and `dogdetector_14.hef` carry the version string 3.30.0
  in their headers and run on this robot, so the 3.30.0 container that built
  them is also fine. Nothing newer than 3.31.0.
- The compiler is Linux only: on Windows 11 it runs in its Docker container
  (WSL2), as it did for dogpose_14.

## Steps (PowerShell, from this folder)
1. Unpack the relay export (JPEGs + labels.jsonl), e.g. to `D:\wimz\relay_export`.
2. `python prepare_dataset.py --export D:\wimz\relay_export --out D:\wimz\pose_ds`
   Read the tables it prints (frames and distinct bursts per class) and work
   through `review.csv` (owner tag and label disagree) before training.
3. `python train_classifier.py --data D:\wimz\pose_ds --out D:\wimz\pose_run1`
   Read `report.txt`: the TEST table is whole days the model never saw.
4. In the Dataflow Compiler container, with `D:\wimz` and this folder mounted under `/app`:
   `python /app/compile_hef.py --onnx /app/pose_run1/pose_cls.onnx --data /app/pose_ds --out /app/pose_run1`
   Compare the two tables in `quantised_report.txt`: the quantised model
   should lose little against the float model.
5. Send back `pose_cls.hef`, `classes.json`, `report.txt`, `quantised_report.txt`.

## Not tested
`prepare_dataset.py` was run on the robot against a made-up export.
`train_classifier.py` and `compile_hef.py` have never been run: the robot has
no GPU PyTorch build, no torchvision training data and no Dataflow Compiler.
The field names in labels.jsonl are guesses (the Frame Feed names); pass the
real ones with the `--f-...` options.
