"""
단계별 정확도 측정 → 어느 단계에서 틀리는지 확인 (조건별 정확도표).

[A] 사진 세트 평가 (버스 감지 / 번호판 탐지 / 번호 인식 / 노선 매칭)
    폴더에 사진 + labels.csv
      file,condition,has_bus,plate,in_route
      day_front_000.jpg,day_front,1,서울74사3025,1
    route.json (선택): {"160": ["서울74사3011", ...]}  없으면 in_route=1 인 번호판들로 구성
    선택 열 px1,py1,px2,py2 가 있으면 번호판 탐지를 IoU>=0.5 로 채점

    python evaluate.py --data sim_out/eval_set
    python evaluate.py --data sim_out/eval_set --compare weights/korean_g2_plate.pth

[B] 번호판 crop 평가 (OCR만, 파인튜닝 전/후 비교용)
    폴더에 crop 이미지 + labels.csv (file,text,condition)
    python evaluate.py --crops data/val_crops --compare weights/korean_g2_plate.pth
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2

from matcher import levenshtein, match_plate
from plate_ocr import PlateOCR, normalize_plate, plate_core

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_out")


def read_labels(folder):
    with open(os.path.join(folder, "labels.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def char_acc(pred, gt):
    if not gt:
        return 0.0
    return max(0.0, 1 - levenshtein(pred or "", gt) / len(gt))


def pct(a, b):
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "-"


# ---------------------------------------------------------------- [A] 사진 세트
def eval_images(folder, ocr, bus_det, plate_det):
    rows = read_labels(folder)
    vehicles = None
    rj = os.path.join(folder, "route.json")
    if os.path.exists(rj):
        with open(rj, encoding="utf-8") as f:
            vehicles = sum(json.load(f).values(), [])
    if vehicles is None:
        vehicles = [r["plate"] for r in rows if r.get("in_route") == "1"]

    stats = defaultdict(lambda: defaultdict(int))
    details = []
    for r in rows:
        img = cv2.imread(os.path.join(folder, r["file"]))
        cond = r.get("condition", "all")
        has_bus = r.get("has_bus", "1") == "1"
        gt = normalize_plate(r.get("plate", "")) if r.get("plate") else None
        in_route = r.get("in_route", "0") == "1"
        for key in (cond, "전체"):
            s = stats[key]
            s["n"] += 1
        buses = bus_det.detect(img)
        det_ok = bool(buses) == has_bus
        pred, found_plate, plate_ok = None, False, False
        if buses:
            bus = max(buses, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
            cands = plate_det.detect(img, bus["box"])
            found_plate = bool(cands)
            if found_plate and r.get("px1"):
                gtbox = [int(float(r[k])) for k in ("px1", "py1", "px2", "py2")]
                plate_ok = any(iou(c["box"], gtbox) >= 0.5 for c in cands)
            else:
                plate_ok = found_plate
            for c in cands:
                x1, y1, x2, y2 = c["box"]
                p, _, _ = ocr.read(img[y1:y2, x1:x2])
                if p:
                    pred = p
                    break
        matched = match_plate(pred, vehicles)[0] is not None if pred else False
        for key in (cond, "전체"):
            s = stats[key]
            s["bus_ok"] += det_ok
            if has_bus and gt:
                s["n_plate"] += 1
                s["plate_ok"] += plate_ok
                s["ocr_ok"] += (pred is not None and plate_core(pred) == plate_core(gt))
                s["char_sum"] += char_acc(plate_core(pred) if pred else "", plate_core(gt))
            if has_bus:
                s["n_match"] += 1
                s["match_ok"] += (matched == in_route)
        details.append({**r, "bus_detected": bool(buses), "plate_found": found_plate,
                        "pred": pred, "matched": matched})

    table = ["| 조건 | 버스 감지 | 번호판 탐지 | 번호 인식(완전일치) | 글자 정확도 | 노선 매칭 |",
             "|---|---|---|---|---|---|"]
    for key in sorted(stats, key=lambda k: (k == "전체", k)):
        s = stats[key]
        ch = f"{100 * s['char_sum'] / s['n_plate']:.1f}%" if s["n_plate"] else "-"
        table.append(f"| {key} | {pct(s['bus_ok'], s['n'])} | {pct(s['plate_ok'], s['n_plate'])} | "
                     f"{pct(s['ocr_ok'], s['n_plate'])} | {ch} | {pct(s['match_ok'], s['n_match'])} |")
    return table, details, stats


# ---------------------------------------------------------------- [B] crop
def eval_crops(folder, ocr):
    rows = read_labels(folder)
    stats = defaultdict(lambda: defaultdict(float))
    details = []
    for r in rows:
        img = cv2.imread(os.path.join(folder, r["file"]))
        pred, raw, _ = ocr.read(img)
        gt = r["text"]
        ok = pred is not None and plate_core(pred) == plate_core(gt)
        full = pred == normalize_plate(gt)
        for key in (r.get("condition", "all"), "전체"):
            s = stats[key]
            s["n"] += 1
            s["ok"] += ok
            s["full"] += full
            s["char"] += char_acc(plate_core(pred) if pred else raw, plate_core(gt))
        details.append({"file": r["file"], "gt": gt, "pred": pred, "raw": raw, "ok": ok})
    return stats, details


def crop_table(results):
    """results: {이름: stats}  → 모델 비교 표"""
    names = list(results)
    conds = sorted(results[names[0]], key=lambda k: (k == "전체", k))
    head = "| 조건 | " + " | ".join(f"{n} 인식률 | {n} 글자정확도" for n in names) + " |"
    lines = [head, "|---|" + "---|---|" * len(names)]
    for c in conds:
        cells = []
        for n in names:
            s = results[n][c]
            cells += [f"{100 * s['ok'] / s['n']:.1f}%", f"{100 * s['char'] / s['n']:.1f}%"]
        lines.append(f"| {c} (n={int(results[names[0]][c]['n'])}) | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", help="사진 세트 폴더 (labels.csv)")
    g.add_argument("--crops", help="번호판 crop 폴더 (labels.csv: file,text,condition)")
    ap.add_argument("--compare", help="비교할 파인튜닝 OCR 가중치 경로")
    ap.add_argument("--plate-weights", default="auto")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--name", default=None, help="결과 파일 이름")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    models = {"기본 EasyOCR": None}
    if a.compare:
        models["파인튜닝 EasyOCR"] = a.compare
    name = a.name or os.path.basename(os.path.normpath(a.data or a.crops))
    lines = [f"# 평가 결과: {name}", ""]

    if a.crops:
        results = {}
        for label, w in models.items():
            ocr = PlateOCR(gpu=a.gpu, finetuned_weights=w)
            results[label], det = eval_crops(a.crops, ocr)
            with open(os.path.join(OUT_DIR, f"{name}_{'ft' if w else 'base'}_detail.json"), "w",
                      encoding="utf-8") as f:
                json.dump(det, f, ensure_ascii=False, indent=1)
        lines += ["## 번호 인식 (crop 기준, 지역명 제외 핵심부 완전일치)", ""] + crop_table(results)
    else:
        from bus_detector import BusDetector
        from plate_detector import PlateDetector
        bus_det = BusDetector()
        for label, w in models.items():
            ocr = PlateOCR(gpu=a.gpu, finetuned_weights=w)
            pw = None if a.plate_weights == "none" else a.plate_weights
            plate_det = PlateDetector(weights=pw, ocr_reader=ocr.reader)
            table, det, _ = eval_images(a.data, ocr, bus_det, plate_det)
            lines += [f"## {label} (번호판 탐지 모드: {plate_det.mode})", ""] + table + [""]
            with open(os.path.join(OUT_DIR, f"{name}_{'ft' if w else 'base'}_detail.json"), "w",
                      encoding="utf-8") as f:
                json.dump(det, f, ensure_ascii=False, indent=1)
    out = os.path.join(OUT_DIR, f"{name}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
