"""
접근 판단: 같은 버스(track id)의 박스 면적 변화 추세.
  log(면적)을 시간에 대해 직선 근사 → 기울기 > 0 이면 커짐(접근), < 0 이면 작아짐(멀어짐).
광학흐름과 달리 '그 버스'만 보므로 다른 차의 움직임에 영향받지 않음.
"""
from collections import Counter, deque

import numpy as np

import config

APPROACHING, STOPPED, LEAVING, UNKNOWN = "접근 중", "정차", "멀어지는 중", "판단 중"


class TrackState:
    def __init__(self, tid):
        self.id = tid
        self.history = deque(maxlen=config.APPROACH_WINDOW)   # (frame_idx, log_area)
        self.votes = Counter()                                # OCR 결과 투표
        self.plate = None
        self.matched = None          # 일치한 차량번호
        self.route = None            # 일치한 노선 번호
        self.needs_match = False
        self.match_method = None
        self.motion = UNKNOWN
        self.announced = set()       # 이 버스에 대해 이미 말한 안내 종류
        self.last_seen = 0

    def update_box(self, frame_idx, box):
        x1, y1, x2, y2 = box
        area = max(1, (x2 - x1) * (y2 - y1))
        self.history.append((frame_idx, np.log(area)))
        self.last_seen = frame_idx
        self.motion = self._estimate()

    def _estimate(self):
        if len(self.history) < max(4, config.APPROACH_WINDOW // 2):
            return UNKNOWN
        t = np.array([h[0] for h in self.history], dtype=float)
        a = np.array([h[1] for h in self.history], dtype=float)
        slope = np.polyfit(t - t[0], a, 1)[0]       # 프레임당 log 면적 변화
        if slope > config.APPROACH_GROWTH:
            return APPROACHING
        if slope < config.LEAVE_SHRINK:
            return LEAVING
        return STOPPED

    def add_vote(self, plate, conf):
        self.votes[plate] += 1 + conf
        top, score = self.votes.most_common(1)[0]
        # 가장 많이 나온 번호를 확정 (점수 = 횟수 + 신뢰도 합)
        if score >= config.OCR_VOTES_TO_CONFIRM + 0.5:
            self.plate = top
        return self.plate
