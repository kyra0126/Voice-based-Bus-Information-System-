"""번호 비교: OCR로 읽은 번호판이 기다리는 노선의 운행 차량인지 판단.

안전 원칙: 잘못된 버스를 '일치'로 안내하는 것이 가장 위험하므로
  - 숫자는 반드시 전부 같아야 함 (같은 회사 버스는 번호가 연속인 경우가 많음)
  - OCR이 자주 틀리는 '한글 용도기호' 한 글자 차이와 지역명 차이만 허용
"""
import re

from plate_ocr import plate_core


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _digits(core):
    return re.sub(r"[^0-9]", "", core)


def match_plate(plate, vehicles):
    """
    반환: (일치한 차량번호 or None, 방법)
      exact : 핵심부(지역명 제외, 예: 74사3025) 완전 일치
      digits: 숫자 전부 일치 + 한글 한 글자만 다름, 후보가 하나뿐일 때
    """
    core = plate_core(plate)
    if not core or not vehicles:
        return None, "none"
    cores = {v: plate_core(v) for v in vehicles if plate_core(v)}
    for v, c in cores.items():
        if c == core:
            return v, "exact"
    same_digits = [v for v, c in cores.items() if _digits(c) == _digits(core)]
    if len(same_digits) == 1:
        return same_digits[0], "digits"
    return None, "none"
