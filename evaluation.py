"""Run COCO evaluation (box and mask AP) on the validation split."""
import os

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

import config
from coco_dataset import register_datasets

register_datasets()

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file(config.BASE_CONFIG))
cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(config.CATEGORIES)
cfg.MODEL.WEIGHTS = os.path.join(config.OUTPUT_DIR, "model_final.pth")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.DATASETS.TEST = ("floorplan_val",)
cfg.MODEL.DEVICE = config.DEVICE

predictor = DefaultPredictor(cfg)
evaluator = COCOEvaluator("floorplan_val", cfg, False, output_dir=os.path.join(config.OUTPUT_DIR, "eval"))
val_loader = build_detection_test_loader(cfg, "floorplan_val")

results = inference_on_dataset(predictor.model, val_loader, evaluator)
print(results)
