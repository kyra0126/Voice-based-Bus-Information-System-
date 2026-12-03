"""
2단계: 버스 박스 안에서만 번호판 위치 찾기.

기본: 공개 YOLO 번호판 가중치 (HuggingFace에서 자동 다운로드)
대체: 가중치를 못 받는 환경(오프라인 등)에서는 자동으로
      ① 번호판 색/모양 후보 + ② EasyOCR 글자영역(CRAFT) 후보로 동작
"""
import os
import shutil

import cv2
import numpy as np

import config


def download_plate_weights():
    """HuggingFace에서 번호판 YOLO 가중치를 받아 weights/ 에 저장. 성공 시 경로 반환."""
    if os.path.exists(config.PLATE_YOLO_WEIGHTS):
        return config.PLATE_YOLO_WEIGHTS
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    for repo, fname in config.PLATE_HF_REPOS:
        try:
            p = hf_hub_download(repo_id=repo, filename=fname)
            shutil.copy(p, config.PLATE_YOLO_WEIGHTS)
            print(f"[번호판] 가중치 다운로드 완료: {repo}/{fname}")
            return config.PLATE_YOLO_WEIGHTS
        except Exception as e:  # 네트워크 차단, 저장소 변경 등
            print(f"[번호판] {repo} 다운로드 실패: {type(e).__name__}")
    return None


class PlateDetector:
    def __init__(self, weights="auto", conf=config.PLATE_CONF, ocr_reader=None, device=None):
        """
        weights: "auto"(다운로드 시도) | 파일경로 | None(대체 방식만 사용)
        ocr_reader: easyocr.Reader (대체 방식의 글자영역 탐지에 사용)
        """
        self.conf = conf
        self.device = device
        self.reader = ocr_reader
        self.model = None
        path = download_plate_weights() if weights == "auto" else weights
        if path and os.path.exists(path):
            from ultralytics import YOLO
            self.model = YOLO(path)
            self.mode = "yolo"
        else:
            self.mode = "fallback"
            print("[번호판] YOLO 번호판 가중치 없음 → 색/글자영역 기반 대체 탐지 사용")

    # ------------------------------------------------------------
    def detect(self, frame, bus_box):
        """bus_box 안에서 번호판 후보 박스 리스트 반환 (프레임 좌표, 신뢰도 높은 순)."""
        x1, y1, x2, y2 = bus_box
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return []
        cands = []
        if self.mode == "yolo":
            # YOLO 결과를 먼저 시도 (점수 1 이상으로 항상 우선)
            cands = [(*b[:4], 1.0 + b[4]) for b in self._detect_yolo(roi)]
        # YOLO가 놓치는 경우(멀리 있는 작은 번호판, 사선)를 위해 색/모양 후보도 뒤에 붙임
        cands += self._detect_color(roi)
        if not cands and self.reader is not None:
            cands = self._detect_text(roi)
        out = []
        for (bx1, by1, bx2, by2, score) in cands:
            out.append({"box": [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1], "score": score})
        out.sort(key=lambda d: -d["score"])
        return out[:4]

    def _detect_yolo(self, roi):
        r = self.model.predict(roi, conf=self.conf, verbose=False, device=self.device)[0]
        res = []
        for xyxy, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            res.append((*[int(v) for v in xyxy], float(c)))
        return res

    @staticmethod
    def _plate_shape_ok(w, h, roi_w, roi_h):
        if h < 8 or w < 25:
            return False
        ar = w / float(h)
        # 1줄 번호판(약 4.7:1)과 구형 2줄 번호판(약 2:1, 사선이면 더 작아짐) 모두 허용
        return 1.3 <= ar <= 7.0 and w < 0.6 * roi_w and h < 0.25 * roi_h

    def _detect_color(self, roi):
        """한국 번호판 바탕색(노랑=사업용, 흰색, 파랑=전기차) + 직사각형 모양으로 후보 탐색."""
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        masks = {
            "yellow": cv2.inRange(hsv, (15, 90, 90), (35, 255, 255)),
            "white": cv2.inRange(hsv, (0, 0, 170), (180, 40, 255)),
            "blue": cv2.inRange(hsv, (85, 60, 120), (110, 255, 255)),
        }
        rh, rw = roi.shape[:2]
        res = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        for name, m in masks.items():
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if not self._plate_shape_ok(w, h, rw, rh):
                    continue
                fill = cv2.contourArea(c) / float(w * h)      # 직사각형에 가까울수록 1
                if fill < 0.6:
                    continue
                inner = cv2.cvtColor(roi[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                dark = float((inner < 90).mean())              # 글자(검정) 비율
                if not (0.05 < dark < 0.6):
                    continue
                score = fill * (1.0 if name == "yellow" else 0.8)
                pad = int(0.06 * h)
                res.append((max(0, x - pad), max(0, y - pad), min(rw, x + w + pad),
                            min(rh, y + h + pad), score))
        return res

    def _detect_text(self, roi):
        """EasyOCR CRAFT로 글자영역을 찾고, 번호판 모양인 것만 후보로."""
        rh, rw = roi.shape[:2]
        horiz, _ = self.reader.detect(roi, width_ths=1.5, min_size=10)
        res = []
        for (x1, x2, y1, y2) in (horiz[0] if horiz else []):
            w, h = x2 - x1, y2 - y1
            if self._plate_shape_ok(w, h, rw, rh):
                res.append((max(0, x1), max(0, y1), min(rw, x2), min(rh, y2), 0.5))
        return res
