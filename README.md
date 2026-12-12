# Floorplan Element Detection with Mask R-CNN

Instance segmentation of architectural elements (walls, doors, windows, staircases) in 2D floorplan images, built with Detectron2 and PyTorch. The output is a per-element mask that can feed a 2D-to-3D layout conversion step.

![Sample prediction](outputs/inference_1.png)

## What it does

1. Parses the SVG ground truth of the public [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k) dataset into COCO-format instance annotations.
2. Fine-tunes a COCO-pretrained Mask R-CNN (ResNet-50 FPN, 3x schedule) on four classes: `Wall`, `Door`, `Window`, `Staircase`.
3. Evaluates with the COCO evaluator (box and mask AP) and visualises predictions on the validation split.

## Results

Walls, doors and windows reached roughly 73% in my runs, and staircases were the weakest class. Run `evaluation.py` to reproduce the full COCO box and mask AP table, including per-category numbers, on the validation split.

More predictions are in [`outputs/`](outputs/).

## Training setup

| Item | Value |
|---|---|
| Model | `mask_rcnn_R_50_FPN_3x` (Detectron2 model zoo) |
| Classes | 4 |
| Batch size | 2 images |
| Learning rate | 0.00025 |
| Iterations | 2000 |
| ROI batch size per image | 128 |
| Device | CPU |

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | Shared settings: classes, data folder, output folder, device |
| `parse_svg_to_coco.py` | Convert CubiCasa5K SVG annotations to COCO JSON |
| `coco_dataset.py` | Register the train, val and test splits with Detectron2 |
| `train.py` | Fine-tune the model |
| `evaluation.py` | COCO AP evaluation on the validation split |
| `inference.py` | Run the model on validation images and save visualisations |
| `notebooks/floorplan_detection_colab.py` | Original end-to-end Colab workflow |

## How to run

1. Download and extract [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k) so that `train.txt`, `val.txt` and `test.txt` sit in the dataset root.
2. Install dependencies:

```bash
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

3. Point the scripts at your data and choose an output folder. All three settings are optional and have defaults.

```bash
export DATA_ROOT=data/cubicasa5k          # dataset root (default)
export OUTPUT_DIR=output/floorplan_detection   # checkpoints and results (default)
export DEVICE=cpu                         # or cuda
```

4. Run the pipeline:

```bash
python parse_svg_to_coco.py   # build annotations/{train,val,test}.json
python train.py               # fine-tune (resumes from the last checkpoint)
python evaluation.py          # COCO AP on the validation split
python inference.py           # save prediction images
```

On Windows PowerShell, set variables with `$env:DATA_ROOT = "data/cubicasa5k"`.

The CubiCasa5K data and trained weights are not included in this repository.

## Known limitations

- Staircase detection is weaker than the other classes.
- Training used a short schedule on CPU. A longer GPU run is the obvious next step.
- Settings are read from environment variables. A proper command-line interface would be a nice improvement.
- The scripts have not been tested outside Colab-style environments.

## Next steps

- Report per-class AP and AP50 with a short error analysis.
- Add a GPU training config and compare against a YOLO-seg baseline.
- Export to ONNX and measure inference latency.
- Package inference as a small FastAPI service.
