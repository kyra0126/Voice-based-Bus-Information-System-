"""
약점만 파인튜닝: EasyOCR의 한국어 인식 모델(korean_g2, CRNN = VGG + BiLSTM + CTC)을
번호판 데이터로 추가 학습. YOLO는 건드리지 않음.

학습 결과는 EasyOCR 원본과 같은 형식으로 저장 → plate_ocr.PlateOCR(finetuned_weights=...)
로 그대로 끼워서 사용 (파이프라인 코드 변경 없음).

데이터 (섞어서 사용 가능)
  --synthetic N        : 합성 번호판 N장 (야간·사선 비중 높게, plate_synth.py)
  --data DIR [DIR ...] : 실제 crop 폴더. labels.csv (file,text) 형식
                         - AI Hub 번호판 데이터 / 정류장에서 직접 찍은 번호판 crop
  --make-val DIR       : 조건별 합성 검증 세트 생성 (evaluate.py --crops 로도 사용)

예)
  python finetune_ocr.py --make-val data/val_crops --val-per-cond 50
  python finetune_ocr.py --synthetic 6000 --data data/my_crops --val data/val_crops --epochs 3
  python evaluate.py --crops data/val_crops --compare weights/korean_g2_plate.pth
"""
import argparse
import csv
import math
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config
import plate_synth

IMG_H, MAX_W = 64, 400
TRAIN_CONDS = ["day", "night", "oblique", "night_oblique"]
TRAIN_WEIGHTS = [0.2, 0.25, 0.25, 0.3]      # 약점(야간·사선) 위주


def to_tensor(img):
    """EasyOCR 추론과 같은 전처리: 흑백, 높이 64 비율 유지, [-1, 1] 정규화."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    nw = min(MAX_W, max(16, math.ceil(IMG_H * w / h)))
    img = cv2.resize(img, (nw, IMG_H), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(img).float().div(255).sub(0.5).div(0.5)
    return t.unsqueeze(0)


def collate(batch):
    imgs, texts = zip(*batch)
    W = max(i.shape[2] for i in imgs)
    out = torch.zeros(len(imgs), 1, IMG_H, W)
    for k, im in enumerate(imgs):
        w = im.shape[2]
        out[k, :, :, :w] = im
        if w < W:                                         # EasyOCR과 같은 오른쪽 복제 패딩
            out[k, :, :, w:] = im[:, :, w - 1:w].expand(1, IMG_H, W - w)
    return out, list(texts)


class SynthDataset(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        cond = random.choices(TRAIN_CONDS, TRAIN_WEIGHTS)[0]
        img, text = plate_synth.make_sample(cond)
        return to_tensor(img), text


class FolderDataset(Dataset):
    def __init__(self, folder, augment=True):
        with open(os.path.join(folder, "labels.csv"), encoding="utf-8") as f:
            self.rows = [(os.path.join(folder, r["file"]), r["text"].replace(" ", ""))
                         for r in csv.DictReader(f)]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, text = self.rows[i]
        img = cv2.imread(path)
        if self.augment and random.random() < 0.5:        # 간단한 증강
            if random.random() < 0.5:
                img = plate_synth.night(img)
            if random.random() < 0.5:
                img = plate_synth.perspective(img, random.uniform(0.05, 0.25))
        return to_tensor(img), text


def make_val_set(folder, per_cond, seed=123):
    rng = random.Random(seed)
    np.random.seed(seed)
    os.makedirs(folder, exist_ok=True)
    rows = []
    for cond in TRAIN_CONDS:
        for i in range(per_cond):
            img, text = plate_synth.make_sample(cond, rng=rng)
            fn = f"{cond}_{i:04d}.png"
            cv2.imwrite(os.path.join(folder, fn), img)
            rows.append({"file": fn, "text": text, "condition": cond})
    with open(os.path.join(folder, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "text", "condition"])
        w.writeheader()
        w.writerows(rows)
    print(f"[검증세트] {len(rows)}장 → {folder}")


def quick_eval(val_dir, weights=None, gpu=False):
    """실제 추론 경로(PlateOCR)로 검증 세트 정확도 계산."""
    from evaluate import eval_crops
    from plate_ocr import PlateOCR
    stats, _ = eval_crops(val_dir, PlateOCR(gpu=gpu, finetuned_weights=weights))
    return {k: v["ok"] / v["n"] for k, v in stats.items()}


def train(a):
    import easyocr
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    if a.cpu:
        device = "cpu"
    reader = easyocr.Reader(config.OCR_LANGS, gpu=False, quantize=False, verbose=False)
    model, converter = reader.recognizer, reader.converter
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model = model.to(device).train()
    charset = set(converter.dict)

    parts = []
    if a.synthetic:
        parts.append(SynthDataset(a.synthetic))
    for d in a.data or []:
        ds = FolderDataset(d)
        parts.append(torch.utils.data.ConcatDataset([ds] * a.real_repeat))
        print(f"[데이터] {d}: {len(ds)}장 (x{a.real_repeat})")
    if not parts:
        raise SystemExit("--synthetic 또는 --data 중 하나는 필요합니다.")
    dataset = torch.utils.data.ConcatDataset(parts)
    loader = DataLoader(dataset, batch_size=a.batch, shuffle=True, collate_fn=collate,
                        num_workers=a.workers)

    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total,
                                                pct_start=0.1)
    print(f"[학습] 장치={device}, 샘플={len(dataset)}, 스텝={total}")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        run = 0.0
        for imgs, texts in loader:
            texts = ["".join(c for c in t if c in charset) for t in texts]
            target, length = converter.encode(texts)
            imgs = imgs.to(device)
            preds = model(imgs, None).log_softmax(2)              # (B, T, C)
            T = preds.size(1)
            loss = ctc(preds.permute(1, 0, 2).cpu(), target, torch.full((imgs.size(0),), T,
                       dtype=torch.long), length)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            if step % 20 == 0:
                print(f"  epoch {ep + 1} step {step}/{total} loss {run / 20:.4f} "
                      f"({time.time() - t0:.0f}s)")
                run = 0.0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    # EasyOCR 원본 파일과 같은 형식('module.' 접두사)으로 저장
    sd = {"module." + k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(sd, a.out)
    print(f"[저장] {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--data", nargs="*")
    ap.add_argument("--real-repeat", type=int, default=3, help="실제 데이터 반복 배수")
    ap.add_argument("--val", help="검증 crop 폴더 (학습 전/후 정확도 비교)")
    ap.add_argument("--make-val", help="합성 검증 세트를 만들 폴더")
    ap.add_argument("--val-per-cond", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=config.FINETUNED_OCR_WEIGHTS)
    a = ap.parse_args()

    if a.make_val:
        make_val_set(a.make_val, a.val_per_cond)
        if not (a.synthetic or a.data):
            return
    before = quick_eval(a.val) if a.val else None
    train(a)
    if a.val:
        after = quick_eval(a.val, a.out)
        lines = ["# 파인튜닝 전/후 비교 (검증 세트 인식률)", "",
                 "| 조건 | 기본 EasyOCR | 파인튜닝 EasyOCR | 변화 |", "|---|---|---|---|"]
        for k in sorted(before, key=lambda k: (k == "전체", k)):
            lines.append(f"| {k} | {before[k] * 100:.1f}% | {after[k] * 100:.1f}% | "
                         f"{(after[k] - before[k]) * 100:+.1f}%p |")
        txt = "\n".join(lines)
        print("\n" + txt)
        with open(os.path.splitext(a.out)[0] + "_report.md", "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
