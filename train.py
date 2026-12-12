"""Fine-tune Mask R-CNN (R50-FPN) on the floorplan dataset."""
import os

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer

import config
from coco_dataset import register_datasets

register_datasets()

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file(config.BASE_CONFIG))
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config.BASE_CONFIG)

cfg.DATASETS.TRAIN = ("floorplan_train",)
cfg.DATASETS.TEST = ("floorplan_val",)
cfg.DATALOADER.NUM_WORKERS = 2

cfg.SOLVER.IMS_PER_BATCH = 2
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.MAX_ITER = 2000
cfg.SOLVER.CHECKPOINT_PERIOD = 100

cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(config.CATEGORIES)
cfg.INPUT.MASK_FORMAT = "polygon"
cfg.MODEL.DEVICE = config.DEVICE

cfg.OUTPUT_DIR = config.OUTPUT_DIR
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=True)
trainer.train()
