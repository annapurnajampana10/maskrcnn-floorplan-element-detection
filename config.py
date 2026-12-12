"""Shared settings. Override any value with an environment variable."""
import os

CATEGORIES = ["Wall", "Door", "Window", "Staircase"]

# Folder that contains the extracted CubiCasa5K data and annotations/{train,val,test}.json
DATA_ROOT = os.environ.get("DATA_ROOT", "data/cubicasa5k")

# Where checkpoints, evaluation results and prediction images are written
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output/floorplan_detection")

# "cpu" or "cuda"
DEVICE = os.environ.get("DEVICE", "cpu")

BASE_CONFIG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
