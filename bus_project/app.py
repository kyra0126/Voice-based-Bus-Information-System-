"""
화면 프로그램: 기다리는 버스 번호를 여러 개 입력하고, 실시간 영상과 음성 안내를 확인.

  python app.py

- 버스 번호 입력 후 Enter(또는 '추가') → 목록에 추가, 실행 중에도 추가/삭제 가능
- 영상 소스: 데모(시뮬레이션) / 카메라 / 영상 파일
- API: mock(인증키 없이 테스트) / 서울 / TAGO(전국)
"""
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import config

VIEW_W, VIEW_H = 960, 540


class BusGuideApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("버스 안내 시스템 - Real-Time Bus Detection")
        self.geometry("1320x720")
        self.minsize(1100, 620)

        self.models = None             # (ocr, bus_det, plate_det) 한 번만 로딩
        self.guide = None
        self.worker = None
        self.stop_flag = threading.Event()
        self.frames = queue.Queue(maxsize=2)
        self.logs = queue.Queue()
        self.video_path = None

        self._build_ui()
        self.after(30, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style(self)
        style.configure("Big.TButton", font=("", 15, "bold"), padding=8)
        side = ttk.Frame(self, padding=12)
        side.pack(side="left", fill="y")
        main = ttk.Frame(self, padding=(0, 12, 12, 12))
        main.pack(side="left", fill="both", expand=True)

        # 버스 번호 입력
        ttk.Label(side, text="기다리는 버스 번호", font=("", 16, "bold")).pack(anchor="w")
        row = ttk.Frame(side)
        row.pack(fill="x", pady=(6, 4))
        self.route_entry = ttk.Entry(row, font=("", 18), width=10)
        self.route_entry.pack(side="left", fill="x", expand=True)
        self.route_entry.bind("<Return>", lambda e: self._add_route())
        ttk.Button(row, text="추가", command=self._add_route).pack(side="left", padx=(6, 0))
        self.route_list = tk.Listbox(side, font=("", 18), height=5, activestyle="none")
        self.route_list.pack(fill="x")
        ttk.Button(side, text="선택한 번호 삭제", command=self._remove_route).pack(fill="x", pady=4)
        ttk.Label(side, text="여러 개는 쉼표로 한 번에 입력 가능 (예: 160, 171)",
                  foreground="gray").pack(anchor="w")

        # 영상 소스
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="영상 소스", font=("", 13, "bold")).pack(anchor="w")
        self.source = tk.StringVar(value="demo")
        for val, txt in [("demo", "데모 (시뮬레이션 영상)"), ("camera", "카메라"),
                         ("file", "영상 파일")]:
            ttk.Radiobutton(side, text=txt, value=val, variable=self.source,
                            command=self._on_source).pack(anchor="w")
        cam = ttk.Frame(side)
        cam.pack(fill="x")
        ttk.Label(cam, text="카메라 번호").pack(side="left")
        self.cam_idx = ttk.Entry(cam, width=4)
        self.cam_idx.insert(0, "0")
        self.cam_idx.pack(side="left", padx=4)
        self.file_label = ttk.Label(side, text="(파일 없음)", foreground="gray", wraplength=300)
        self.file_label.pack(anchor="w")

        # API
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="버스위치정보 API", font=("", 13, "bold")).pack(anchor="w")
        self.api = ttk.Combobox(side, values=["mock", "seoul", "tago"], state="readonly", width=10)
        self.api.set("mock")
        self.api.pack(anchor="w")
        k = ttk.Frame(side)
        k.pack(fill="x", pady=2)
        ttk.Label(k, text="인증키").pack(side="left")
        self.key = ttk.Entry(k, show="*")
        self.key.insert(0, config.BUS_API_KEY)
        self.key.pack(side="left", fill="x", expand=True, padx=4)
        c = ttk.Frame(side)
        c.pack(fill="x")
        ttk.Label(c, text="TAGO 도시코드").pack(side="left")
        self.city = ttk.Entry(c, width=6)
        self.city.insert(0, "25")
        self.city.pack(side="left", padx=4)

        self.voice = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="음성 안내 켜기", variable=self.voice).pack(anchor="w", pady=(10, 0))
        self.others = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="다른 노선 버스도 안내", variable=self.others).pack(anchor="w")

        self.start_btn = ttk.Button(side, text="▶ 시작", style="Big.TButton", command=self._toggle)
        self.start_btn.pack(fill="x", pady=(14, 4))
        self.status = ttk.Label(side, text="대기 중", foreground="gray")
        self.status.pack(anchor="w")

        # 영상 + 안내 기록
        self.view = tk.Label(main, bg="black", text="▶ 시작을 누르세요", fg="white",
                             font=("", 18))
        self.view.pack(fill="both", expand=True)
        self.banner = tk.Label(main, text="", font=("", 22, "bold"), fg="#0a7d2c", anchor="w")
        self.banner.pack(fill="x", pady=(6, 2))
        self.log = tk.Text(main, height=6, font=("", 13), state="disabled")
        self.log.pack(fill="x")

    # ------------------------------------------------------------ 버스 번호
    def routes(self):
        return list(self.route_list.get(0, "end"))

    def _add_route(self):
        text = self.route_entry.get().replace(" ", ",")
        added = []
        for r in [t.strip() for t in text.split(",") if t.strip()]:
            if r not in self.routes():
                self.route_list.insert("end", r)
                added.append(r)
        self.route_entry.delete(0, "end")
        if added:
            self._routes_changed(f"{', '.join(added)}번 버스를 추가했습니다.")

    def _remove_route(self):
        sel = self.route_list.curselection()
        if not sel:
            return
        r = self.route_list.get(sel[0])
        self.route_list.delete(sel[0])
        self._routes_changed(f"{r}번 버스를 목록에서 뺐습니다.")

    def _routes_changed(self, msg):
        if self.guide:
            self.guide.set_routes(self.routes())
            self.guide.speaker.say(msg)
        else:
            self._log(msg)

    # ------------------------------------------------------------ 실행/정지
    def _on_source(self):
        if self.source.get() == "file":
            p = filedialog.askopenfilename(filetypes=[("영상", "*.mp4 *.mov *.avi *.mkv"),
                                                      ("모든 파일", "*.*")])
            if p:
                self.video_path = p
                self.file_label.config(text=os.path.basename(p), foreground="black")
            elif not self.video_path:
                self.source.set("demo")

    def _toggle(self):
        if self.worker and self.worker.is_alive():
            self.stop_flag.set()
            self.start_btn.config(text="▶ 시작")
            self.status.config(text="정지 중...")
            return
        if not self.routes():
            # 입력칸에 쓰고 바로 시작 누른 경우도 처리
            if self.route_entry.get().strip():
                self._add_route()
            else:
                messagebox.showinfo("버스 번호", "기다리는 버스 번호를 먼저 입력하세요.")
                return
        self.stop_flag.clear()
        self.start_btn.config(text="■ 정지")
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _make_source(self):
        src = self.source.get()
        if src == "demo":
            import simulate
            gen = simulate.demo_frames()
            return (lambda: (True, next(gen))), simulate.FPS, None
        if src == "camera":
            cap = cv2.VideoCapture(int(self.cam_idx.get() or 0))
        else:
            cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없습니다. (카메라 권한/파일 경로 확인)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 12
        return cap.read, fps, cap

    def _run(self):
        cap = None
        try:
            from bus_api import make_api
            from pipeline import BusGuide
            from tts import Speaker

            if self.models is None:
                self._set_status("모델 로딩 중... (처음 한 번은 1~2분)")
                from bus_detector import BusDetector
                from plate_detector import PlateDetector
                from plate_ocr import PlateOCR
                ocr = PlateOCR(finetuned_weights="auto")
                self.models = (ocr, BusDetector(), PlateDetector(weights="auto",
                                                                 ocr_reader=ocr.reader))
            ocr, bus_det, plate_det = self.models
            bus_det.reset()

            api_kind = self.api.get()
            mock_file = os.path.join(config.BASE_DIR, "mock_routes.json")
            if api_kind == "mock" and (self.source.get() == "demo" or not os.path.exists(mock_file)):
                import simulate
                simulate.write_mock_routes(mock_file)
            api = make_api(api_kind, key=self.key.get().strip(), city_code=self.city.get().strip(),
                           mock_file=mock_file)
            speaker = Speaker(engine="auto" if self.voice.get() else "none")
            orig_say = speaker.say

            def say_and_log(text):          # 안내 문장을 화면에도 표시
                orig_say(text)
                self.logs.put(text)
            speaker.say = say_and_log

            self.guide = BusGuide(self.routes(), api, bus_det, plate_det, ocr, speaker,
                                  announce_others=self.others.get())
            speaker.say(", ".join(self.guide.routes) + "번 버스를 기다립니다.")

            read, fps, cap = self._make_source()
            realtime = self.source.get() != "camera"     # 파일/데모는 원래 속도로 재생
            idx, t0, shown = 0, time.time(), 0
            while not self.stop_flag.is_set():
                t_start = time.time()
                ok, frame = read()
                if not ok:
                    break
                vis, _ = self.guide.process(frame, idx)
                idx += 1
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put(vis)
                if idx % 10 == 0:
                    self._set_status(f"실행 중 | {idx / (time.time() - t0):.1f} FPS | "
                                     f"버스 {len(self.guide.tracks)}대 확인")
                if realtime:
                    time.sleep(max(0, 1.0 / fps - (time.time() - t_start)))
            self._set_status("정지됨")
        except Exception as e:
            self._set_status(f"오류: {e}")
            self.logs.put(f"[오류] {type(e).__name__}: {e}")
        finally:
            if cap is not None:
                cap.release()
            self.guide = None
            self.after(0, lambda: self.start_btn.config(text="▶ 시작"))

    # ------------------------------------------------------------ 화면 갱신
    def _set_status(self, text):
        self.after(0, lambda: self.status.config(text=text))

    def _log(self, text):
        self.log.config(state="normal")
        self.log.insert("end", time.strftime("[%H:%M:%S] ") + text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _poll(self):
        try:
            frame = self.frames.get_nowait()
            w = max(320, self.view.winfo_width())
            h = max(180, self.view.winfo_height())
            fh, fw = frame.shape[:2]
            s = min(w / fw, h / fh)
            frame = cv2.resize(frame, (int(fw * s), int(fh * s)))
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.view.config(image=img, text="")
            self.view.image = img
        except queue.Empty:
            pass
        while not self.logs.empty():
            text = self.logs.get()
            self._log(text)
            if "버스가" in text:
                self.banner.config(text="🔊 " + text)
        self.after(30, self._poll)

    def _on_close(self):
        self.stop_flag.set()
        self.after(200, self.destroy)


if __name__ == "__main__":
    BusGuideApp().mainloop()
