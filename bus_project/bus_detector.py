"""1단계: YOLO 사전학습 모델로 '버스'만 감지 + ByteTrack으로 같은 버스 추적."""
from ultralytics import YOLO

import config


class BusDetector:
    def __init__(self, weights=config.BUS_YOLO_WEIGHTS, conf=config.BUS_CONF,
                 classes=config.BUS_CLASSES, device=None):
        self.model = YOLO(weights)
        self.conf = conf
        self.classes = classes
        self.device = device

    def _parse(self, result, with_ids):
        out = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        ids = boxes.id.int().tolist() if (with_ids and boxes.id is not None) else [None] * len(boxes)
        for tid, xyxy, c in zip(ids, boxes.xyxy.tolist(), boxes.conf.tolist()):
            out.append({"id": tid, "box": [int(v) for v in xyxy], "conf": float(c)})
        return out

    def track(self, frame):
        """영상용: 프레임 간 같은 버스에 같은 id를 부여."""
        r = self.model.track(frame, persist=True, classes=self.classes, conf=self.conf,
                             tracker=config.TRACKER_CFG, verbose=False, device=self.device)[0]
        return self._parse(r, with_ids=True)

    def detect(self, frame):
        """사진 1장용 (평가 스크립트에서 사용)."""
        r = self.model.predict(frame, classes=self.classes, conf=self.conf,
                               verbose=False, device=self.device)[0]
        return self._parse(r, with_ids=False)

    def reset(self):
        """영상이 바뀔 때 트래커 상태 초기화."""
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            for t in getattr(self.model.predictor, "trackers", []) or []:
                t.reset()
