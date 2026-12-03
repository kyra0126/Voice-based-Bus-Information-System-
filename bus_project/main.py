"""
실행 진입점.

예)
  # 화면 프로그램 (버스 번호 여러 개 입력, 영상 표시)
  python app.py

  # 웹캠(0번), 서울 API, 160번·171번 버스 기다림
  python main.py --source 0 --route 160 171 --api seoul --key <디코딩키> --show

  # 영상 파일, 인증키 없이 테스트 (mock_routes.json 의 차량번호 사용)
  python main.py --source bus_stop_video_12fps.mp4 --route 160 --api mock --mock-file mock_routes.json

  # 파인튜닝한 OCR 가중치 사용
  python main.py --source video.mp4 --route 160 --ocr-weights weights/korean_g2_plate.pth
"""
import argparse
import json
import time

import cv2

import config


def build_guide(args, speaker=None):
    from bus_api import make_api
    from bus_detector import BusDetector
    from pipeline import BusGuide
    from plate_detector import PlateDetector
    from plate_ocr import PlateOCR
    from tts import Speaker

    print("[초기화] 모델 로딩 중...")
    ocr = PlateOCR(gpu=args.gpu, finetuned_weights=args.ocr_weights)
    bus_det = BusDetector(weights=args.bus_weights)
    plate_det = PlateDetector(weights=args.plate_weights, ocr_reader=ocr.reader)
    api = make_api(args.api, key=args.key, city_code=args.city_code, mock_file=args.mock_file)
    speaker = speaker or Speaker(engine=args.tts)
    return BusGuide(args.route, api, bus_det, plate_det, ocr, speaker,
                    announce_others=args.announce_others)


def run(args):
    if not args.route:
        args.route = input("기다리는 버스 번호를 입력하세요 (여러 개는 쉼표로): ")
    if isinstance(args.route, list):
        args.route = ",".join(args.route)
    guide = build_guide(args)
    guide.speaker.say(", ".join(guide.routes) + "번 버스를 기다립니다.")

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 12
    writer = None
    idx, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis, _ = guide.process(frame, idx)
        if args.save:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
        if args.show:
            cv2.imshow("Bus Guide", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        idx += 1
    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    guide.speaker.wait()
    print(f"[완료] {idx}프레임, {idx / max(1e-6, time.time() - t0):.1f} FPS")
    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            json.dump(guide.events, f, ensure_ascii=False, indent=1)


def get_parser():
    p = argparse.ArgumentParser(description="시각장애인을 위한 실시간 버스 안내")
    p.add_argument("--source", default="0", help="카메라 번호(0) 또는 영상 파일 경로")
    p.add_argument("--route", nargs="+", help="기다리는 노선 번호, 여러 개 가능 (예: --route 160 171)")
    p.add_argument("--api", choices=["seoul", "tago", "mock"], default="mock")
    p.add_argument("--key", default=config.BUS_API_KEY, help="공공데이터포털 디코딩 인증키")
    p.add_argument("--city-code", default="25", help="TAGO 도시코드 (예: 대전 25)")
    p.add_argument("--mock-file", default="mock_routes.json")
    p.add_argument("--bus-weights", default=config.BUS_YOLO_WEIGHTS)
    p.add_argument("--plate-weights", default="auto", help="auto | 경로 | none")
    p.add_argument("--ocr-weights", default="auto",
                   help="auto=weights/korean_g2_plate.pth 있으면 사용 | 경로 | none=기본 EasyOCR")
    p.add_argument("--tts", default=config.TTS_ENGINE,
                   choices=["auto", "gtts", "say", "pyttsx3", "none"])
    p.add_argument("--announce-others", action="store_true", help="다른 노선 버스도 안내")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--show", action="store_true", help="화면에 결과 표시")
    p.add_argument("--save", help="결과 영상 저장 경로 (예: out.mp4)")
    p.add_argument("--log", help="이벤트 로그 json 저장 경로")
    return p


if __name__ == "__main__":
    a = get_parser().parse_args()
    if a.plate_weights == "none":
        a.plate_weights = None
    if a.ocr_weights == "none":
        a.ocr_weights = None
    run(a)
