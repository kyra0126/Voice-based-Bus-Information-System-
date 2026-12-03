"""
전체 파이프라인:  카메라 → 버스 감지(YOLO) → 번호판 탐지(YOLO) → 번호 인식(EasyOCR)
                 → 번호 비교(버스위치정보 API) → 접근 판단(박스 크기) → 음성 안내(TTS)
"""
import cv2

import config
from approach import APPROACHING, LEAVING, STOPPED, TrackState
from draw import draw_labels
from matcher import match_plate


class BusGuide:
    def __init__(self, routes, api, bus_detector, plate_detector, ocr, speaker,
                 announce_others=False):
        self.set_routes(routes)
        self.api = api
        self.bus_det = bus_detector
        self.plate_det = plate_detector
        self.ocr = ocr
        self.speaker = speaker
        self.announce_others = announce_others
        self.tracks = {}
        self.announced_by_plate = {}     # 같은 버스가 track id가 바뀌어도 중복 안내 방지
        self.events = []
        self.api_error_said = set()
        self._noid = 0

    def set_routes(self, routes):
        """기다리는 노선 목록 (실행 중에도 바꿀 수 있음). 문자열이면 쉼표로 구분."""
        if isinstance(routes, str):
            routes = routes.replace(" ", ",").split(",")
        self.routes = [str(r).strip() for r in routes if str(r).strip()]
        for tr in getattr(self, "tracks", {}).values():    # 이미 본 버스도 다시 비교
            if tr.plate:
                tr.matched = tr.route = None
                tr.needs_match = True

    # ------------------------------------------------------------
    def _say(self, frame_idx, tr, kind, text):
        done = self.announced_by_plate.setdefault(tr.matched or tr.plate or f"#{tr.id}", set())
        if kind in done:
            return
        done.add(kind)
        tr.announced.add(kind)
        self.speaker.say(text)
        self.events.append({"frame": frame_idx, "type": "announce", "track": tr.id,
                            "plate": tr.plate, "kind": kind, "text": text})

    def _read_plate(self, frame, frame_idx, tr, bus_box):
        cands = self.plate_det.detect(frame, bus_box)
        for c in cands:
            x1, y1, x2, y2 = c["box"]
            plate, raw, conf = self.ocr.read(frame[y1:y2, x1:x2])
            if plate:
                before = tr.plate
                tr.add_vote(plate, conf)
                self.events.append({"frame": frame_idx, "type": "ocr", "track": tr.id,
                                    "plate": plate, "raw": raw, "conf": round(conf, 3)})
                if tr.plate and tr.plate != before:
                    self.events.append({"frame": frame_idx, "type": "confirmed",
                                        "track": tr.id, "plate": tr.plate})
                return c["box"]
        return cands[0]["box"] if cands else None

    def _match(self, frame_idx, tr):
        """기다리는 노선들 중 이 번호판을 운행 중인 노선을 찾음."""
        tr.matched = tr.route = None
        tr.needs_match = False
        for route in self.routes:
            vehicles = self.api.get_vehicles(route)
            if vehicles is None:
                if route not in self.api_error_said:
                    self.api_error_said.add(route)
                    self.speaker.say(f"{route}번 노선 정보를 불러올 수 없습니다.")
                continue
            v, method = match_plate(tr.plate, vehicles)
            if v:
                tr.matched, tr.route, tr.match_method = v, route, method
                break
        self.events.append({"frame": frame_idx, "type": "match", "track": tr.id,
                            "plate": tr.plate, "route": tr.route, "matched": tr.matched,
                            "method": tr.match_method})

    # ------------------------------------------------------------
    def process(self, frame, frame_idx):
        buses = self.bus_det.track(frame)
        labels, vis = [], frame.copy()
        for b in buses:
            tid = b["id"]
            if tid is None:                        # 추적 확정 전 → 임시 id
                self._noid -= 1
                tid = self._noid
            tr = self.tracks.setdefault(tid, TrackState(tid))
            tr.update_box(frame_idx, b["box"])

            # 번호판 확정 전에는 N프레임마다, 확정 후에는 가끔만 OCR
            plate_box = None
            every = config.OCR_EVERY_N_FRAMES * (1 if tr.plate is None else 5)
            if frame_idx % every == 0:
                prev_plate = tr.plate
                plate_box = self._read_plate(frame, frame_idx, tr, b["box"])
                if tr.plate and tr.plate != prev_plate:
                    tr.needs_match = True
            if tr.plate and tr.needs_match:
                self._match(frame_idx, tr)

            # 음성 안내 (기다리는 노선 버스만)
            if tr.matched:
                if tr.motion == APPROACHING and "arrive" not in self.announced_by_plate.get(tr.matched, set()):
                    # 이미 도착 안내를 한 버스가 정류장 안에서 앞으로 조금 움직이는 경우는 제외
                    self._say(frame_idx, tr, "approach",
                              f"기다리시는 {tr.route}번 버스가 접근 중입니다.")
                elif tr.motion == STOPPED:
                    self._say(frame_idx, tr, "arrive",
                              f"{tr.route}번 버스가 도착했습니다. 탑승하세요.")
                elif tr.motion == LEAVING:
                    self._say(frame_idx, tr, "leave", f"{tr.route}번 버스가 떠나고 있습니다.")
            elif tr.plate and self.announce_others and tr.motion == APPROACHING:
                self._say(frame_idx, tr, "other", "다른 노선 버스가 접근 중입니다.")

            # 화면 표시
            x1, y1, x2, y2 = b["box"]
            color = (0, 180, 0) if tr.matched else (160, 160, 160)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            if plate_box:
                px1, py1, px2, py2 = plate_box
                cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 200, 255), 2)
            tag = f"{tr.route}번 일치" if tr.matched else ("다른 버스" if tr.plate else "확인 중")
            labels.append((x1, max(0, y1 - 34),
                           f"ID{tid} {tr.plate or '?'} | {tag} | {tr.motion}", color))
        return draw_labels(vis, labels), buses
