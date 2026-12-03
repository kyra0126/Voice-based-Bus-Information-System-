"""
한국 버스 번호판 합성 + 조건별 증강 (주간 / 야간 / 사선).
- 시뮬레이션 영상의 번호판
- 파인튜닝용 학습 데이터 (공개 데이터·직접 촬영 데이터를 보완)
"""
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

import config
from draw import get_font

BUS_LETTERS = "사아바자"           # 사업용(버스) 번호판 용도 기호
STYLES = {                         # 바탕색(RGB), 글자색
    "yellow": ((250, 200, 20), (20, 20, 20)),    # 사업용 (대부분의 버스)
    "white": ((245, 245, 245), (20, 20, 20)),
    "blue": ((70, 160, 220), (20, 20, 20)),      # 전기차
}


def random_plate(rng=random):
    region = rng.choice(config.PLATE_REGIONS)
    return f"{region}{rng.randint(70, 79)}{rng.choice(BUS_LETTERS)}{rng.randint(0, 9999):04d}"


def render_plate(text, style="yellow", height=110):
    """번호판 정면 이미지 (BGR). 비율은 실제 1열 번호판(520x110)과 비슷하게."""
    bg, fg = STYLES[style]
    w = int(height * 4.7)
    img = Image.new("RGB", (w, height), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([2, 2, w - 3, height - 3], outline=(30, 30, 30), width=max(2, height // 30))
    font = get_font(int(height * 0.78))
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    scale_x = min(1.0, (w * 0.92) / tw)
    # 글자 폭이 넘치면 가로로만 압축 (실제 번호판 글꼴도 좁음)
    tmp = Image.new("RGB", (tw + 10, th + 10), bg)
    ImageDraw.Draw(tmp).text((5 - l, 5 - t), text, font=font, fill=fg)
    tmp = tmp.resize((int((tw + 10) * scale_x), th + 10))
    img.paste(tmp, ((w - tmp.width) // 2, (height - tmp.height) // 2))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 증강
def perspective(img, strength, rng=random):
    """사선 촬영 흉내: 한쪽이 작아지는 원근 변형."""
    h, w = img.shape[:2]
    s = strength * h
    side = rng.choice([-1, 1])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if side > 0:
        dst = np.float32([[0, 0], [w, s], [w, h - s], [0, h]])
    else:
        dst = np.float32([[0, s], [w, 0], [w, h], [0, h - s]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # 가로로도 눌림
    return cv2.resize(out, (int(w * (1 - strength * 0.8)), h))


def night(img, rng=random):
    """야간: 어둡게 + 노이즈 + 감마 + 가끔 번짐(전조등)."""
    g = rng.uniform(1.8, 3.0)
    out = ((img / 255.0) ** g * 255 * rng.uniform(0.5, 0.9)).astype(np.float32)
    out += np.random.normal(0, rng.uniform(4, 12), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        h, w = out.shape[:2]
        glow = np.zeros_like(out, dtype=np.float32)
        cv2.circle(glow, (rng.randint(0, w), rng.randint(0, h)), int(h * 0.9), (255, 255, 230), -1)
        glow = cv2.GaussianBlur(glow, (0, 0), h * 0.5)
        out = np.clip(out + glow * rng.uniform(0.2, 0.5), 0, 255).astype(np.uint8)
    return out


def degrade(img, rng=random):
    """공통: 해상도 저하, 블러, JPEG 압축."""
    h, w = img.shape[:2]
    s = rng.uniform(0.25, 0.7)
    small = cv2.resize(img, (max(20, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.3, 1.2))
    q = rng.randint(30, 90)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def make_sample(condition="day", text=None, style=None, rng=random):
    """번호판 crop 하나 생성. condition: day | night | oblique | night_oblique"""
    text = text or random_plate(rng)
    style = style or rng.choices(list(STYLES), weights=[0.8, 0.1, 0.1])[0]
    img = render_plate(text, style)
    if "oblique" in condition:
        img = perspective(img, rng.uniform(0.15, 0.35), rng)
    if "night" in condition:
        img = night(img, rng)
    else:
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.8, 1.2), beta=rng.uniform(-20, 20))
    # 테두리 여백 (탐지 박스가 딱 맞지 않는 상황)
    pad = rng.randint(0, 8)
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return degrade(img, rng), text
