# Pose picture classifier: training and compiling (training PC, not the robot)

Status: scripts only. **Do not run until the relay reports at least 300 stand
and 300 lie crops, from several days and both dogs.** `prepare_dataset.py`
checks this itself and stops if it is not met. The robot side is not built.

Classes: `sit`, `stand`, `lie`, `other` (play_bow, jumping, moving, other).
Model: MobileNetV2, 224x224, input = letterboxed dog crop, RGB.

## Versions
- Robot: HailoRT 4.21.0 (`hailortcli --version`, `dpkg -l | grep hailo` on tb5).
- Compiler: **Hailo Dataflow Compiler 3.30.0**, the container that built
  `dogpose_14.hef` and `dogdetector_14.hef` (both carry the version string
  3.30.0 in their headers and run on this robot). Morgan's decision,
  2026-12-27. `compile_hef.py` stops on any other version.
- The compiler is Linux only: on Windows 11 it runs in its Docker container
  (WSL2), as it did for dogpose_14.

## Data rules
- Minimum to run: 300 relay stand, 300 relay lie, 3 relay days, 2 selected
  dogs. Each is a setting (`--min-stand`, `--min-lie`, `--min-days`,
  `--min-dogs`); with pose-labelled existing photos (`--extra`) fewer relay
  crops may do. Prefer 7 or more days before trusting a result.
- Test set: whole relay days only. Existing photos go to train and
  validation only (`--extra-val-frac`, default 0.10), and crops of one source
  image or video always stay in the same split.
- Existing photos (the dogpose_14 set, Pomeranian photos) need a pose label
  first: `--crop-yolo IMAGES LABELS OUT` cuts the dog boxes into
  `OUT/unlabelled` exactly as the robot's Frame Feed cuts its crops, and
  writes `OUT/sources.csv` (which source each crop came from). Check the
  groups there, sort the crops into `OUT/sit`, `stand`, `lie`, `other`, then
  pass `--extra OUT`.
- Rows in `labels` with source `robot` are ignored. `dog_visible` and
  `dog_count` come from the newest row whose source equals `label_by`.
- Hand review (`review.csv`) only for: owner tag (sit / lie down / stand)
  against the label, or owner row against the newest claude row.

## Steps (PowerShell, from this folder)
1. Unpack the relay export (`images/<sample_id>.jpg` + `labels.jsonl`), e.g. to `D:\wimz\relay_export`.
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
`prepare_dataset.py` is covered by `tests/ai/test_pose_classifier_dataset.py`
and was run on the robot against a made-up export in the relay's layout.
`train_classifier.py` and `compile_hef.py` have never been run: the robot has
no GPU and no Dataflow Compiler. "Newest" label row means the latest
`created_at` / `labeled_at` / `ts` if the rows carry one, otherwise the last
row in the list.
