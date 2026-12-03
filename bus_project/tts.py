"""
5단계: 음성 안내. 백그라운드 스레드에서 재생해서 영상 처리가 멈추지 않음.

엔진 우선순위 (auto):
  macOS : gTTS(인터넷) → say(오프라인, 한국어 'Yuna')
  기타  : gTTS → pyttsx3 → 출력만
"""
import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time

import config


class Speaker:
    def __init__(self, engine=config.TTS_ENGINE, save_dir=None):
        self.engine = engine
        self.save_dir = save_dir      # 시뮬레이션에서 mp3 저장용
        self.log = []                 # (시간, 문장)
        self.q = queue.Queue()
        self._count = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def say(self, text):
        print(f"🔊 {text}")
        self.log.append((time.time(), text))
        if self.engine != "none" or self.save_dir:
            self.q.put(text)

    def wait(self, timeout=30):
        """남은 안내를 모두 처리할 때까지 대기 (프로그램 종료 전)."""
        end = time.time() + timeout
        while not self.q.empty() and time.time() < end:
            time.sleep(0.1)

    # ------------------------------------------------------------
    def _worker(self):
        while True:
            text = self.q.get()
            try:
                self._speak(text)
            except Exception as e:
                print(f"[TTS] 재생 실패: {type(e).__name__}: {e}")
            self.q.task_done()

    def _speak(self, text):
        mac = platform.system() == "Darwin"
        if self.save_dir:                         # 파일로만 저장 (시뮬레이션)
            self._count += 1
            path = os.path.join(self.save_dir, f"announce_{self._count:02d}.mp3")
            if self._gtts(text, path):
                return
            with open(path.replace(".mp3", ".txt"), "w", encoding="utf-8") as f:
                f.write(text)
            return
        eng = self.engine
        if eng in ("auto", "gtts"):
            tmp = os.path.join(tempfile.gettempdir(), "bus_info.mp3")
            if self._gtts(text, tmp) and self._play(tmp):
                return
            if eng == "gtts":
                return
        if eng in ("auto", "say") and mac:
            subprocess.run(["say", "-v", "Yuna", text], check=False)
            return
        if eng in ("auto", "pyttsx3"):
            try:
                import pyttsx3
                e = pyttsx3.init()
                e.say(text)
                e.runAndWait()
            except Exception:
                pass

    @staticmethod
    def _gtts(text, path):
        try:
            from gtts import gTTS
            gTTS(text=text, lang="ko").save(path)
            return True
        except Exception:
            return False

    @staticmethod
    def _play(path):
        system = platform.system()
        if system == "Darwin":
            cmd = ["afplay", path]
        elif system == "Windows":
            os.startfile(path)  # noqa
            return True
        else:
            player = next((p for p in ("mpg123", "ffplay", "cvlc") if shutil.which(p)), None)
            if not player:
                return False
            cmd = [player, path] if player != "ffplay" else [player, "-nodisp", "-autoexit",
                                                              "-loglevel", "quiet", path]
        return subprocess.run(cmd, check=False).returncode == 0
