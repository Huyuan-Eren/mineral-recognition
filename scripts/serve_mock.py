import sys
from pathlib import Path

import numpy as np
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.domain import SegmentationResult
from backend.app.main import app


class StubSegmenter:
    class_names = ["background", "quartz", "calcite"]

    def segment(self, image_bgr):
        height, width = image_bgr.shape[:2]
        mask = np.zeros((height, width), dtype=np.int32)
        mask[:, : width // 2] = 1
        mask[:, width // 2 :] = 2
        return SegmentationResult(mask=mask, class_names=self.class_names)


app.state.segmenter = StubSegmenter()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
