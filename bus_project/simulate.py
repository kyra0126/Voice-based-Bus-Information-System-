"""
시뮬레이션: 실제 정류장 영상 없이도 전체 파이프라인을 끝까지 검증.

- 실제 버스 사진(ultralytics 내장 bus.jpg, 또는 --bus-image 로 직접 찍은 사진)에
  합성 한국 번호판을 붙이고, 확대/축소로 '다가옴 → 정차 → 떠남' 영상을 만듦
- 주간/야간/사선 조건, 기다리는 버스/다른 노선 버스 시나리오
- MockBusAPI 로 노선 차량번호를 흉내 → 실제 YOLO·EasyOCR·매칭·접근판단·TTS 를 그대로 실행
- 결과: sim_out/*.mp4 (주석 영상), sim_out/report.md (시나리오별 기대 vs 실제)

또한 --make-eval-set N 으로 evaluate.py 용 조건별 테스트 사진 세트를 생성.

  python simulate.py                       # 시나리오 전체 실행
  python simulate.py --make-eval-set 40    # 평가용 사진 세트 생성
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np

import config
import plate_synth

SIM_DIR = os.path.join(config.BASE_DIR, "sim_out")
W, H, FPS = 1280, 720, 12

# bus.jpg 안에서 버스 영역과 번호판을 붙일 위치 (직접 찍은 사진이면 --plate-pos 로 지정)
DEFAULT_BUS_CROP = (0, 220, 810, 780)       # x1, y1, x2, y2
DEFAULT_PLATE_POS = (548, 618, 150)          # 번호판 좌상단 x, y, 폭


def default_bus_image():
    import ultralytics
    return os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")


class SceneMaker:
    def __init__(self, bus_image=None, crop=DEFAULT_BUS_CROP, plate_pos=DEFAULT_PLATE_POS):
        src = cv2.imread(bus_image or default_bus_image())
        if src is None:
            raise FileNotFoundError(bus_image)
        self.src, self.crop, self.plate_pos = src, crop, plate_pos
        # 배경: 사진의 건물(위)·보도(아래)를 늘려 붙이고 흐리게
        top = cv2.resize(src[0:200], (W, H // 2))
        bottom = cv2.resize(src[820:1080], (W, H - H // 2))
        self.bg = cv2.GaussianBlur(np.vstack([top, bottom]), (0, 0), 6)

    def bus_with_plate(self, plate_text, style="yellow"):
        img = self.src.copy()
        x, y, pw = self.plate_pos
        plate = plate_synth.render_plate(plate_text, style, height=110)
        plate = cv2.resize(plate, (pw, int(pw / 4.7)), interpolation=cv2.INTER_AREA)
        img[y:y + plate.shape[0], x:x + plate.shape[1]] = plate
        x1, y1, x2, y2 = self.crop
        return img[y1:y2, x1:x2]

    def frame(self, bus, scale, cx, ground_y, condition="day"):
        """bus 패치를 scale 배로 (cx, ground_y)에 놓은 프레임 한 장."""
        canvas = self.bg.copy()
        bh, bw = bus.shape[:2]
        nw, nh = int(bw * scale), int(bh * scale)
        patch = cv2.resize(bus, (nw, nh), interpolation=cv2.INTER_AREA)
        x0, y0 = int(cx - nw / 2), int(ground_y - nh)
        # 캔버스 밖으로 나가는 부분 자르기
        sx0, sy0 = max(0, -x0), max(0, -y0)
        ex, ey = min(nw, W - x0), min(nh, H - y0)
        if ex > sx0 and ey > sy0:
            canvas[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex] = patch[sy0:ey, sx0:ex]
        return apply_condition(canvas, condition)


def apply_condition(img, condition, rng=None):
    rng = rng or random.Random(0)
    out = img
    if "oblique" in condition:                # 화면 전체를 사선으로 기울임
        s = 0.18
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = np.float32([[0, H * s * 0.5], [W, 0], [W, H], [0, H * (1 - s * 0.5)]])
        out = cv2.warpPerspective(out, cv2.getPerspectiveTransform(src, dst), (W, H),
                                  borderMode=cv2.BORDER_REPLICATE)
    if "night" in condition:
        f = (out / 255.0) ** 1.8 * 255 * 0.75
        f += np.random.normal(0, 6, f.shape)
        out = np.clip(f, 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------------ 시나리오
TARGET_ROUTE = "160"
ROUTE_VEHICLES = ["서울74사3011", "서울74사3025", "서울74사3048", "서울74사3102"]
OTHER_PLATE = "서울71사9087"

# 화면 프로그램(app.py) 데모용: 여러 노선 버스가 차례로 지나감
DEMO_ROUTES = {
    "160": ROUTE_VEHICLES,
    "171": [OTHER_PLATE, "서울71사9120"],
    "273": ["서울75사2731", "서울75사2755"],
}
DEMO_SEQUENCE = [            # (번호판, 조건, 동작)
    ("서울74사3025", "day", "approach_stop_leave"),        # 160번
    ("서울71사9087", "day", "approach_stop_leave"),        # 171번
    ("서울75사2755", "night", "approach_stop_leave"),      # 273번
    ("서울72사5555", "day", "approach_stop_leave"),        # 등록 안 된 버스
    ("서울74사3102", "oblique", "approach_stop_leave"),    # 160번
]


def write_mock_routes(path=None):
    path = path or os.path.join(config.BASE_DIR, "mock_routes.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEMO_ROUTES, f, ensure_ascii=False, indent=1)
    return path


def demo_frames(bus_image=None, loop=True):
    """데모 영상 프레임을 끝없이 생성 (버스 사이에 빈 화면 1초)."""
    scene = SceneMaker(bus_image)
    while True:
        for plate, cond, kind in DEMO_SEQUENCE:
            bus = scene.bus_with_plate(plate)
            for s, cx, gy in motion_track(kind):
                yield scene.frame(bus, s, cx, gy, cond)
            for _ in range(FPS):
                yield apply_condition(scene.bg.copy(), cond)
        if not loop:
            return


SCENARIOS = [
    # 이름, 번호판, 조건, 동작, 기대 안내
    ("01_target_day", "서울74사3025", "day", "approach_stop_leave",
     ["approach", "arrive", "leave"]),
    ("02_other_route_day", OTHER_PLATE, "day", "approach_stop", []),
    ("03_target_night", "서울74사3048", "night", "approach_stop", ["approach", "arrive"]),
    ("04_target_oblique", "서울74사3102", "oblique", "approach_stop", ["approach", "arrive"]),
]


def motion_track(kind, n_approach=30, n_stop=14, n_leave=16):
    """프레임별 (scale, cx, ground_y). 커지면 접근, 그대로면 정차, 작아지면 떠남."""
    seq = []
    for i in range(n_approach):
        p = i / (n_approach - 1)
        seq.append((0.40 + 0.78 * p, 820 - 200 * p, 470 + 230 * p))
    if "stop" in kind:
        seq += [seq[-1]] * n_stop
    if "leave" in kind:
        last = seq[-1]
        for i in range(1, n_leave + 1):
            p = i / n_leave
            seq.append((last[0] - 0.55 * p, last[1] - 260 * p, last[2] - 170 * p))
    return seq


def run_scenarios(args):
    from bus_api import MockBusAPI
    from main import build_guide, get_parser
    from tts import Speaker

    os.makedirs(SIM_DIR, exist_ok=True)
    write_mock_routes()

    scene = SceneMaker(args.bus_image)
    margs = get_parser().parse_args([])
    margs.route, margs.api, margs.tts = TARGET_ROUTE, "mock", "none"
    margs.mock_file = os.path.join(config.BASE_DIR, "mock_routes.json")
    margs.plate_weights = args.plate_weights if args.plate_weights != "none" else None
    margs.ocr_weights = None if args.ocr_weights == "none" else args.ocr_weights

    results = []
    guide = None
    for name, plate, cond, kind, expected in SCENARIOS:
        print(f"\n=== 시나리오 {name} | 번호판 {plate} | 조건 {cond} | 동작 {kind} ===")
        out_dir = os.path.join(SIM_DIR, name)
        os.makedirs(out_dir, exist_ok=True)
        speaker = Speaker(engine="none", save_dir=out_dir if args.save_audio else None)
        if guide is None:
            guide = build_guide(margs, speaker=speaker)
        else:                                  # 모델은 재사용, 상태만 초기화
            from pipeline import BusGuide
            guide = BusGuide(TARGET_ROUTE, MockBusAPI(json_path=margs.mock_file),
                             guide.bus_det, guide.plate_det, guide.ocr, speaker)
        guide.bus_det.reset()

        bus = scene.bus_with_plate(plate)
        writer = cv2.VideoWriter(os.path.join(SIM_DIR, f"{name}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for idx, (s, cx, gy) in enumerate(motion_track(kind)):
            frame = scene.frame(bus, s, cx, gy, cond)
            vis, _ = guide.process(frame, idx)
            writer.write(vis)
            if idx in (5, 25, 40):
                cv2.imwrite(os.path.join(out_dir, f"frame_{idx:02d}.jpg"), vis)
        writer.release()
        speaker.wait()

        got = [e["kind"] for e in guide.events if e["type"] == "announce"]
        confirmed = [e["plate"] for e in guide.events if e["type"] == "confirmed"]
        ok = got == expected
        results.append({"scenario": name, "plate": plate, "condition": cond, "motion": kind,
                        "expected": expected, "announced": got,
                        "confirmed_plate": confirmed[-1] if confirmed else None,
                        "texts": [e["text"] for e in guide.events if e["type"] == "announce"],
                        "pass": ok})
        with open(os.path.join(out_dir, "events.json"), "w", encoding="utf-8") as f:
            json.dump(guide.events, f, ensure_ascii=False, indent=1)
        print(f"  기대 {expected} / 실제 {got} → {'PASS' if ok else 'FAIL'}")

    write_report(results)


def write_report(results):
    lines = ["# 시뮬레이션 결과", "",
             f"기다리는 노선: **{TARGET_ROUTE}번** / 노선 운행 차량(Mock API): "
             f"{', '.join(ROUTE_VEHICLES)}", "",
             "| 시나리오 | 번호판 | 조건 | 인식·확정 번호 | 기대 안내 | 실제 안내 | 결과 |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['scenario']} | {r['plate']} | {r['condition']} | "
                     f"{r['confirmed_plate'] or '-'} | {', '.join(r['expected']) or '(안내 없음)'} | "
                     f"{', '.join(r['announced']) or '(안내 없음)'} | "
                     f"{'✅ PASS' if r['pass'] else '❌ FAIL'} |")
    lines += ["", "## 실제 음성 안내 문장", ""]
    for r in results:
        lines.append(f"- **{r['scenario']}**: " + (" → ".join(r["texts"]) or "(안내 없음)"))
    n = sum(r["pass"] for r in results)
    lines += ["", f"**통과 {n}/{len(results)}**"]
    with open(os.path.join(SIM_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(SIM_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\n" + "\n".join(lines))


# ------------------------------------------------------------------ 평가용 사진 세트
def make_eval_set(n_per_cond, bus_image=None, seed=0):
    """evaluate.py 형식의 조건별 테스트 사진 + labels.csv 생성."""
    rng = random.Random(seed)
    np.random.seed(seed)
    scene = SceneMaker(bus_image)
    out = os.path.join(SIM_DIR, "eval_set")
    os.makedirs(out, exist_ok=True)
    rows = []
    conds = ["day_front", "day_oblique", "night_front", "night_oblique"]
    for cond in conds:
        for i in range(n_per_cond):
            no_bus = rng.random() < 0.1                 # 10%는 버스 없는 사진
            in_route = rng.random() < 0.5
            plate = rng.choice(ROUTE_VEHICLES) if in_route else plate_synth.random_plate(rng)
            if no_bus:
                img = apply_condition(scene.bg.copy(), cond.replace("_front", ""), rng)
                plate, in_route = "", 0
            else:
                bus = scene.bus_with_plate(plate)
                s = rng.uniform(0.75, 1.2)
                img = scene.frame(bus, s, rng.uniform(560, 720), rng.uniform(620, 715),
                                  cond.replace("_front", ""))
            fn = f"{cond}_{i:03d}.jpg"
            cv2.imwrite(os.path.join(out, fn), img)
            rows.append({"file": fn, "condition": cond, "has_bus": int(not no_bus),
                         "plate": plate, "in_route": int(in_route)})
    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "route.json"), "w", encoding="utf-8") as f:
        json.dump({TARGET_ROUTE: ROUTE_VEHICLES}, f, ensure_ascii=False)
    print(f"[평가세트] {len(rows)}장 → {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bus-image", help="직접 찍은 버스 사진 (기본: ultralytics bus.jpg)")
    ap.add_argument("--plate-weights", default="auto")
    ap.add_argument("--ocr-weights", default="auto", help="auto | 경로 | none")
    ap.add_argument("--save-audio", action="store_true", help="안내 음성을 mp3로 저장(gTTS)")
    ap.add_argument("--make-eval-set", type=int, default=0, metavar="N",
                    help="조건별 N장씩 평가용 사진 생성")
    a = ap.parse_args()
    if a.make_eval_set:
        make_eval_set(a.make_eval_set, a.bus_image)
    else:
        run_scenarios(a)
