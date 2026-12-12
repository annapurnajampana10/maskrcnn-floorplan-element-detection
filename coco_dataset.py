"""Register the CubiCasa5K COCO-format splits with Detectron2."""
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances

import config

SPLITS = ("train", "val", "test")


def register_datasets():
    ann_dir = os.path.join(config.DATA_ROOT, "annotations")
    for split in SPLITS:
        name = f"floorplan_{split}"
        json_file = os.path.join(ann_dir, f"{split}.json")

        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
            MetadataCatalog.remove(name)

        register_coco_instances(name, {}, json_file, config.DATA_ROOT)
        MetadataCatalog.get(name).thing_classes = config.CATEGORIES
        print(f"Registered '{name}' from {json_file}")


if __name__ == "__main__":
    register_datasets()
