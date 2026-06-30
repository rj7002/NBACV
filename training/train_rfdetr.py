#!/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
import os
from rfdetr import RFDETRBase

DATASET_DIR = os.path.join(os.path.dirname(__file__), "basketball-player-detection-3.coco")

if __name__ == "__main__":
    model = RFDETRBase()

    model.train(
        dataset_dir=DATASET_DIR,
        epochs=50,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir=os.path.join(os.path.dirname(__file__), "rfdetr_output"),
    )
