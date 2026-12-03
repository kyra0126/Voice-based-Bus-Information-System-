"""
3단계: EasyOCR로 번호판 글자 인식 + 결과 정제.

- allowlist로 번호판에 나올 수 있는 글자만 허용
- 정규식으로 한국 번호판 형식(지역 + 숫자2~3 + 한글1 + 숫자4)만 통과
- finetune_ocr.py로 학습한 가중치를 그대로 끼워 쓸 수 있음 (파이프라인 변경 없음)
"""
import os
import re

import cv2
import easyocr
import torch

import config

PLATE_RE = re.compile(r"(" + "|".join(config.PLATE_REGIONS) + r")?(\d{2,3})([가-힣])(\d{4})")


def normalize_plate(text):
    """'서울 74사 1234' → '서울74사1234'. 형식이 아니면 None."""
    if not text:
        return None
    t = re.sub(r"[^0-9가-힣]", "", text)
    m = PLATE_RE.search(t)
    if not m:
        return None
    region = m.group(1) or ""
    return f"{region}{m.group(2)}{m.group(3)}{m.group(4)}"


def _clean_two_row(top, bottom):
    """2줄 번호판: 윗줄 = 지역명 + 숫자 2자리, 아랫줄 = 한글 1자 + 숫자 4자리 로 정리.
    (볼트·테두리 장식을 숫자로 읽는 오류 제거)"""
    region = next((r for r in config.PLATE_REGIONS if r in top), "")
    digits = re.sub(r"[^0-9]", "", top.split(region)[-1] if region else top)[:2]
    m = re.search(r"([가-힣])\D*(\d{4})", bottom)
    if not m:
        return top + bottom
    return f"{region}{digits}{m.group(1)}{m.group(2)}"


def plate_core(plate):
    """지역명을 뺀 핵심부 '74사1234' (지역명은 인식이 자주 틀려서 비교 시 분리)."""
    m = PLATE_RE.search(plate or "")
    return f"{m.group(2)}{m.group(3)}{m.group(4)}" if m else None


def load_recognizer_weights(reader, path):
    """파인튜닝한 CRNN 가중치를 EasyOCR 인식기에 다시 끼워 넣기."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    target = reader.recognizer.module if isinstance(reader.recognizer, torch.nn.DataParallel) \
        else reader.recognizer
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    target.load_state_dict(sd)
    target.eval()


class PlateOCR:
    def __init__(self, gpu=False, finetuned_weights=None):
        """
        finetuned_weights: None=기본 EasyOCR, "auto"=weights/korean_g2_plate.pth 있으면 사용, 경로
        """
        if finetuned_weights == "auto":
            finetuned_weights = config.FINETUNED_OCR_WEIGHTS if os.path.exists(
                config.FINETUNED_OCR_WEIGHTS) else None
        self.finetuned = finetuned_weights
        # 파인튜닝 가중치를 넣으려면 양자화(quantize)를 끄고 로드해야 함
        self.reader = easyocr.Reader(config.OCR_LANGS, gpu=gpu, verbose=False,
                                     quantize=finetuned_weights is None)
        if finetuned_weights:
            load_recognizer_weights(self.reader, finetuned_weights)
            print(f"[OCR] 파인튜닝 가중치 사용: {finetuned_weights}")

    @staticmethod
    def _variants(crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        h = gray.shape[0]
        if h < 64:                                    # 작은 번호판은 키워서 인식
            s = 64.0 / h
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(gray)  # 야간·역광 보정
        return [gray, clahe]

    def _recognize(self, img):
        res = self.reader.recognize(img, allowlist=config.OCR_ALLOWLIST, detail=1,
                                    paragraph=False)
        if not res:
            return "", 0.0
        return "".join(r[1] for r in res), float(sum(r[2] for r in res) / len(res))

    def read_raw(self, crop):
        """번호판 crop 한 장을 텍스트로 인식 (전처리 변형 중 가장 좋은 결과).
        가로/세로 비율이 작으면 구형 2줄 번호판으로 보고 윗줄·아랫줄을 따로 읽어 합침."""
        h, w = crop.shape[:2]
        two_row = w / float(h) < 2.8
        best, best_score = ("", 0.0), -1.0
        for img in self._variants(crop):
            cands = [(*self._recognize(img), 0.0)]
            if two_row:
                H = img.shape[0]
                top, _ = self._recognize(img[: int(H * 0.48)])       # 예: 서울74
                bottom, c2 = self._recognize(img[int(H * 0.38):])    # 예: 사4853
                cands.append((_clean_two_row(top, bottom), c2, 0.5))   # 2줄 모양이면 우선
            for text, conf, bonus in cands:
                score = conf + bonus + (1.0 if normalize_plate(text) else 0.0)  # 형식 맞는 결과 우선
                if score > best_score:
                    best, best_score = (text, conf), score
        return best

    def read(self, crop):
        """반환: (정규화된 번호판 or None, 원문, 신뢰도)"""
        if crop is None or crop.size == 0:
            return None, "", 0.0
        raw, conf = self.read_raw(crop)
        return normalize_plate(raw), raw, conf
