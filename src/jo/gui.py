"""Desktop window over `jo blur`: batch list, review of suspect spans, settings."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk

import cv2

from .applog import folder as log_folder, log, start as start_log
from .cli import load_settings
from .ffmpeg import NO_WINDOW, resolve_tool
from .metrics import Box, iou
from .progress import ENV as PROGRESS_ENV, PREFIX as PROGRESS, STAGES, duration, remaining
from .report import apply_corrections, corrections_sha, load_manual, suspect_spans
from .runner import _load_json, _write_json_atomic, render_spec, sha256

NEEDS_RENDER = "상자를 고쳤습니다. 다시 렌더해야 승인할 수 있습니다."
WINDOW, PANEL, VIEWER, TIMELINE, TRACK, LINE = "#e6e6e6", "#fafafa", "#2b2b2b", "#1d3b31", "#142a23", "#c9c9c4"
PRIMARY, LOW, COUNT, CHECKED, ERROR, MANUAL = "#1d6b48", "#f2c200", "#7fc4ff", "#b9c4bd", "#a3261a", "#ff5a4a"
REASONS = {"low_score": "낮은 점수", "count_change": "상자 수 변화"}
NOTES = {"input_sha256_mismatch": "원본이 승인 때와 다름", "faces_sha256_mismatch": "검출 결과가 승인 때와 다름",
         "corrections_not_rendered": "바뀐 내용을 다시 렌더함. 다시 확인 필요", "no_detections": "검출 0건"}
STYLE_NAMES = {"mosaic": "모자이크", "blur": "블러"}
AUTOMATIC = ("workers", "x264_threads")  # chosen from the processor count; the window never writes them
STAGE_NAMES = {"detect": "얼굴 검출", "gray": "2차 재검사", "background": "2차 재검사", "evidence": "2차 재검사",
               "extend": "2차 재검사", "render": "렌더링"}


# ---- pure logic ----

def _fit(video, view):
    """Letterboxed placement (left, top, width, height) of a video inside a view."""
    width = min(view[0], view[1] * video[0] / video[1])
    height = width * video[1] / video[0]
    return (view[0] - width) / 2, (view[1] - height) / 2, width, height


def video_to_canvas(point, video, view):
    left, top, width, height = _fit(video, view)
    return left + point[0] * width / video[0], top + point[1] * height / video[1]


def canvas_to_video(point, video, view):
    left, top, width, height = _fit(video, view)
    return round((point[0] - left) * video[0] / width), round((point[1] - top) * video[1] / height)


def add_box(manual, first, last, box):
    entry = {"from": first, "to": last, "box": list(box)}
    return {**manual, "add": [*manual.get("add", []), entry], "remove": list(manual.get("remove", [])), "approved": False}


def remove_box(manual, faces, clicked, frame, first, last):
    """Drop a drawn box, or hide a detected one on every frame of the range, following its track."""
    add, remove = list(manual.get("add", [])), list(manual.get("remove", []))
    if clicked.get("source") == "manual":
        add = [e for e in add if not (e["box"] == list(clicked["box"]) and e["from"] <= frame <= e["to"])]
    else:
        track, target = clicked.get("track_id"), Box(*clicked["box"])
        for index in range(first, last + 1):
            for item in faces.get(str(index), []):
                same = item.get("track_id") == track if track is not None else iou(Box(*item["box"]), target) >= .5
                if same:
                    remove.append({"from": index, "to": index, "box": list(item["box"])})
    return {**manual, "add": add, "remove": remove, "approved": False}


def approval_reason(manual, meta, checked, total):
    if corrections_sha(manual) != meta.get("rendered_corrections_sha256"):
        return NEEDS_RENDER
    if checked < total:
        return f"확인하지 않은 구간이 {total - checked}곳 있습니다."
    return None


def child_command(source, output, config, *, frozen=None, executable=None):
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    head = [executable or sys.executable] + ([] if frozen else ["-m", "jo"])
    return [*head, "blur", str(source), str(output), "--config", str(config)]


def write_settings(path, values):
    def toml(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value)
        return json.dumps(str(value), ensure_ascii=False)  # a JSON string is a valid TOML basic string

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key} = {toml(value)}\n" for key, value in values.items()), encoding="utf-8")


class Frames:
    """Exact frame access: frame K returned by read(K) is frame K of a sequential decode."""

    def __init__(self, path):
        self.path = str(path)
        self._open()

    def _open(self):
        self.capture, self.next = cv2.VideoCapture(self.path), 0

    def _seek(self, index):
        target = index
        while target > 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            if int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) == target:
                self.next = target
                return
            target = max(0, target - 100)
        self.close()
        self._open()

    def read(self, index):
        if not self.next <= index <= self.next + 90:  # short hops forward are cheaper to decode through
            self._seek(index)
        while self.next <= index:
            if not self.capture.grab():
                self.close()
                self._open()
                return None
            self.next += 1
        ok, image = self.capture.retrieve()
        return image if ok else None

    def close(self):
        self.capture.release()


def _clock(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def _set_aside(path):
    """Rename to the first free .bak name; an existing file is never overwritten."""
    number = 1
    while (target := path.with_name(f"{path.name}.bak{number if number > 1 else ''}")).exists():
        number += 1
    path.rename(target)


def _enable(widget, on):
    widget.configure(state="normal" if on else "disabled")
    if isinstance(widget, tk.Button):  # a disabled primary button must not look pressable
        widget.configure(bg=PRIMARY if on else LINE, disabledforeground="#4a4a4a")


def _span_key(span):
    return f"{span['start']}-{span['end']}-{','.join(span['reasons'])}"


# ---- window ----

class App:
    def __init__(self, root):
        self.root = root
        self.home = Path(os.environ.get("APPDATA") or Path.home()) / "faceDetection"
        self.config = self.home / "jo.toml"
        self.process = self.lines = self.review = self.play_job = self.photo = self.image = self.drag = None
        self.names, self.current, self.tail, self.run_folders = [], None, [], None
        self.frame, self.selected, self.syncing = 0, None, False

        root.title("faceDetection")
        root.iconbitmap(default=str(Path(__file__).with_name("icon.ico")))
        root.geometry("1280x800")
        root.minsize(1100, 700)
        root.configure(bg=WINDOW)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._unexpected
        self._style()

        saved = _load_json(self.home / "gui.json")
        self.source_dir = tk.StringVar(value=str(saved.get("input") or ""))
        self.output_dir = tk.StringVar(value=str(saved.get("output") or ""))

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=8)
        self.jobs_tab, self.review_tab, self.settings_tab = (ttk.Frame(self.tabs, padding=10) for _ in range(3))
        for tab, title in ((self.jobs_tab, "작업 목록"), (self.review_tab, "검수"), (self.settings_tab, "설정")):
            self.tabs.add(tab, text=title)
        self._build_settings()
        self._build_jobs()
        self._build_review()
        self.refresh()
        self._show_review()
        root.after(200, self._check_tools)

    def _unexpected(self, kind, value, trace):
        log.error("window error", exc_info=(kind, value, trace))
        messagebox.showerror("오류", f"{kind.__name__}: {value}\n\n자세한 내용은 로그에 남겼습니다.\n{log_folder()}")

    def _open_logs(self):
        try:
            log_folder().mkdir(parents=True, exist_ok=True)
            os.startfile(log_folder())
        except OSError as exc:
            messagebox.showerror("로그 폴더", f"{exc}\n\n{log_folder()}")

    def _style(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
            font.nametofont(name).configure(family="Segoe UI", size=10)
        for name in ("TFrame", "TLabel", "TCheckbutton", "TRadiobutton", "TNotebook"):
            style.configure(name, background=WINDOW)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Panel.TLabel", background=PANEL)
        style.configure("Error.TLabel", foreground=ERROR)
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=26)

    def _primary(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, bg=PRIMARY, fg="white", activebackground=TIMELINE,
                         activeforeground="white", relief="flat", padx=16, pady=3)

    def _check_tools(self):
        try:
            resolve_tool("ffmpeg")
            resolve_tool("ffprobe")
            return True
        except FileNotFoundError:
            messagebox.showwarning("FFmpeg 필요", "ffmpeg와 ffprobe를 찾을 수 없습니다.\n\n명령 창에서 아래를 실행한 뒤 "
                                   "프로그램을 다시 여세요.\n\nwinget install Gyan.FFmpeg")
            return False

    # ---- settings tab ----

    def _build_settings(self):
        tab = self.settings_tab
        try:
            settings = load_settings(self.config if self.config.is_file() else None)
            note = ""
        except Exception as exc:  # a bad saved file must not stop the window
            settings = load_settings(None)
            note = f"저장된 설정을 읽지 못해 기본값을 씁니다: {exc}"
        self.settings = settings
        self.fields = {
            "model": tk.StringVar(value=str(settings.model)), "blocks": tk.StringVar(value=str(settings.blocks)),
            "detect_every": tk.StringVar(value=str(settings.detect_every)), "codec": tk.StringVar(value=settings.codec),
            "review_score": tk.StringVar(value=str(settings.review_score)),
            "review_ignore_edge": tk.BooleanVar(value=settings.review_ignore_edge),
            "style": tk.StringVar(value=STYLE_NAMES[settings.style])}
        tab.columnconfigure(1, weight=1)

        def row(number, text, widget, **grid):
            ttk.Label(tab, text=text).grid(row=number, column=0, sticky="w", padx=(0, 12), pady=4)
            widget.grid(row=number, column=1, **{"sticky": "w", "pady": 4, **grid})

        def spin(key, low, high, step=1):
            return ttk.Spinbox(tab, textvariable=self.fields[key], from_=low, to=high, increment=step, width=8)

        row(0, "모델 파일", ttk.Entry(tab, textvariable=self.fields["model"]), sticky="ew")
        ttk.Button(tab, text="찾아보기", command=self._pick_model).grid(row=0, column=2, padx=(6, 0))
        row(1, "얼굴당 최대 칸 수 (작을수록 강함)", spin("blocks", 2, 8))
        row(2, "검출 간격 (프레임, 1 권장)", spin("detect_every", 1, 4))
        row(3, "코덱", ttk.Combobox(tab, textvariable=self.fields["codec"], values=("libx264", "h264_nvenc"),
                                  state="readonly", width=14))
        row(4, "확인할 점수 기준", spin("review_score", .3, .8, .05))
        row(5, "화면 가장자리", ttk.Checkbutton(tab, text="가장자리 5% 안의 상자 수 변화는 무시",
                                          variable=self.fields["review_ignore_edge"]))
        row(6, "가리는 방식", ttk.Combobox(tab, textvariable=self.fields["style"], values=tuple(STYLE_NAMES.values()),
                                       state="readonly", width=14))
        automatic = load_settings(None)
        row(7, "병렬 처리", ttk.Label(tab, text=f"자동: 검출 프로세스 {automatic.workers}개, "
                                               f"x264 스레드 {automatic.x264_threads}개"))
        self.save_button = self._primary(tab, "저장", self._save_and_reload)
        self.save_button.grid(row=8, column=1, sticky="w", pady=10)
        self.settings_note = ttk.Label(tab, text=note, wraplength=900)
        self.settings_note.grid(row=9, column=0, columnspan=3, sticky="w")
        ttk.Button(tab, text="로그 폴더 열기", command=self._open_logs).grid(row=10, column=1, sticky="w", pady=(16, 0))

    def _pick_model(self):
        path = filedialog.askopenfilename(filetypes=[("ONNX 모델", "*.onnx"), ("모든 파일", "*.*")])
        if path:
            self.fields["model"].set(str(Path(path)))

    def _save_settings(self):
        temporary = self.config.with_name("jo.toml.tmp")
        try:
            values = {key: variable.get() for key, variable in self.fields.items()}
            values["style"] = next(key for key, name in STYLE_NAMES.items() if name == values["style"])
            for key in ("blocks", "detect_every"):
                values[key] = int(values[key])
            values["review_score"] = float(values["review_score"])
            if not .3 <= values["review_score"] <= .8:
                raise ValueError("확인할 점수 기준은 0.3에서 0.8 사이여야 합니다.")
            # The default model is left out so that moving the program folder keeps working.
            if not values["model"].strip() or Path(values["model"]) == load_settings(None).model:
                del values["model"]
            write_settings(temporary, values)
            self.settings = load_settings(temporary)
            temporary.replace(self.config)
        except (OSError, ValueError) as exc:
            self.tabs.select(self.settings_tab)
            messagebox.showerror("설정 오류", str(exc))
            return False
        self.settings_note.configure(text="저장했습니다.")
        return True

    def _save_and_reload(self):
        if self._save_settings() and self.review:
            self.open_review(self.review["name"], self.review["source"], self.review["output"])

    # ---- jobs tab ----

    def _build_jobs(self):
        tab = self.jobs_tab
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(2, weight=1)
        self.folder_widgets = []
        for number, (text, variable) in enumerate((("원본 폴더", self.source_dir), ("출력 폴더", self.output_dir))):
            ttk.Label(tab, text=text).grid(row=number, column=0, sticky="w", padx=(0, 8), pady=2)
            entry = ttk.Entry(tab, textvariable=variable)
            entry.grid(row=number, column=1, sticky="ew")
            entry.bind("<Return>", lambda _e: self._folders_changed())
            entry.bind("<FocusOut>", lambda _e: self._folders_changed())
            button = ttk.Button(tab, text="찾아보기", command=lambda v=variable: self._pick_folder(v))
            button.grid(row=number, column=2, padx=(6, 0))
            self.folder_widgets += [entry, button]

        columns = (("name", "파일", 320), ("spans", "확인할 구간", 100), ("status", "상태", 140), ("why", "이유", 500))
        self.table = ttk.Treeview(tab, columns=[c[0] for c in columns], show="headings", selectmode="browse")
        for key, text, width in columns:
            self.table.heading(key, text=text, anchor="w")
            self.table.column(key, width=width, stretch=key in ("name", "why"))
        self.table.tag_configure("failed", foreground=ERROR)
        self.table.grid(row=2, column=0, columnspan=3, sticky="nsew", pady=8)
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._sync())
        self.table.bind("<Double-1>", lambda _e: self._review_selected())
        self.empty = ttk.Frame(tab, style="Panel.TFrame", padding=24)
        ttk.Label(self.empty, text="원본 폴더를 고르면 영상 목록이 나옵니다.", style="Panel.TLabel").pack(pady=8)
        self.empty_button = self._primary(self.empty, "원본 폴더 고르기", lambda: self._pick_folder(self.source_dir))
        self.empty_button.pack()

        bar = ttk.Frame(tab)
        bar.grid(row=3, column=0, columnspan=3, sticky="ew")
        self.start_button = self._primary(bar, "처리 시작", self.start_run)
        self.stop_button = ttk.Button(bar, text="중단", command=self.stop_run)
        self.retry_button = ttk.Button(bar, text="다시 처리", command=self.start_run)
        self.open_button = ttk.Button(bar, text="검수하기", command=self._review_selected)
        for button in (self.start_button, self.stop_button, self.retry_button, self.open_button):
            button.pack(side="left", padx=(0, 6))
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1, length=220)
        self.progress_label = ttk.Label(bar)
        self.progress_label.pack(side="left")
        self.footer = ttk.Label(tab)
        self.footer.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _pick_folder(self, variable):
        path = filedialog.askdirectory(initialdir=variable.get() or None)
        if path:
            variable.set(str(Path(path)))
            self._folders_changed()

    def _folders(self):
        values = [v.get().strip().strip('"') for v in (self.source_dir, self.output_dir)]
        return tuple(Path(v).resolve() if v else None for v in values)

    def _folders_changed(self):
        source, output = self._folders()
        try:
            _write_json_atomic(self.home / "gui.json", {"input": self.source_dir.get(), "output": self.output_dir.get()})
        except OSError:
            pass  # remembering folders is a convenience only
        if self.review and (self.review["source"], self.review["output"]) != (source, output):
            self._drop_review()
        self.refresh()

    def refresh(self):
        source, output = self.run_folders if self.process else self._folders()
        try:
            names = sorted((p.name for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
                           key=str.lower) if source else []
        except OSError:
            names = []
        videos = _load_json(output / "STATUS.json").get("videos", {}) if output else {}
        chosen = self.table.selection()
        chosen = self.names[int(chosen[0])] if chosen else None
        self.names = names
        self.table.delete(*self.table.get_children())
        counts = {}
        for number, name in enumerate(names):
            row = videos.get(name, {})
            status, why, tags = row.get("status"), "; ".join(NOTES.get(r, r) for r in row.get("reasons", [])), ()
            if self.process and name == self.current:
                text, why = "처리 중", ""
            elif status == "failed":
                text, tags = "실패", ("failed",)
            elif status == "reviewed":
                manual = _load_json(output / f"{Path(name).stem}.manual.json")
                text = "승인함" if manual.get("approved") is True else "검수 필요"
            else:
                text = {"review_required": "검수 필요", "no_suspects": "확인할 구간 없음"}.get(status, "대기")
            counts[text] = counts.get(text, 0) + 1
            self.table.insert("", "end", iid=str(number), values=(name, row.get("spans", ""), text, why), tags=tags)
        if chosen in names:
            self.table.selection_set(str(names.index(chosen)))
        summary = " · ".join(f"{key} {value}" for key, value in counts.items())
        self.footer.configure(text=f"전체 {len(names)}{' · ' + summary if summary else ''}    승인 전 영상은 공개하지 마세요.")
        if names:
            self.empty.place_forget()
        else:
            self.empty.place(in_=self.table, relx=.5, rely=.5, anchor="center")
            self.empty.lift()
        self._sync()

    def _selected_row(self):
        chosen = self.table.selection()
        if not chosen:
            return None, None
        values = self.table.item(chosen[0], "values")
        return self.names[int(chosen[0])], values[2]

    def _sync(self):
        running = self.process is not None
        name, status = self._selected_row()

        for widget in (*self.folder_widgets, self.empty_button, self.save_button):
            _enable(widget, not running)
        _enable(self.start_button, not running and bool(self.names))
        _enable(self.stop_button, running)
        _enable(self.retry_button, not running and status == "실패")
        _enable(self.open_button, not running and status not in (None, "실패", "대기"))

    def _review_selected(self):
        name, status = self._selected_row()
        if not self.process and name and status not in ("실패", "대기"):
            if self.open_review(name, *self._folders()):
                self.tabs.select(self.review_tab)

    # ---- running ----

    def _write_applied_settings(self):
        """Put the settings in use back into the file the child reads, ignoring unsaved edits in the form."""
        values = {key: value for key, value in asdict(self.settings).items() if key not in AUTOMATIC}
        if values["model"] == load_settings(None).model:
            del values["model"]
        try:
            write_settings(self.config, values)
        except OSError as exc:
            messagebox.showerror("설정 오류", str(exc))
            return False
        return True

    def start_run(self, folders=None, *, save_form=True):
        if self.process:
            return
        source, output = folders or self._folders()
        if not source or not output:
            messagebox.showinfo("폴더 필요", "원본 폴더와 출력 폴더를 모두 고르세요.")
            return
        if not self._check_tools() or not (self._save_settings() if save_form else self._write_applied_settings()):
            return
        if not self.settings.model.is_file():
            self.tabs.select(self.settings_tab)
            messagebox.showerror("모델 파일 없음", f"모델 파일이 없습니다. 설정에서 고르세요.\n\n{self.settings.model}")
            return
        environment = {**os.environ, PROGRESS_ENV: "1"}
        if not getattr(sys, "frozen", False):
            environment["PYTHONPATH"] = os.pathsep.join(
                filter(None, [str(Path(__file__).resolve().parents[1]), environment.get("PYTHONPATH")]))
        self._stop_play()
        if self.review:  # the run replaces the output file, so let go of it
            self.review["frames_reader"].close()
        try:
            process = subprocess.Popen(
                child_command(source, output, self.config), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace", env=environment, creationflags=NO_WINDOW)
        except OSError as exc:
            log.exception("could not start processing")
            messagebox.showerror("실행 실패", str(exc))
            return
        log.info("processing %s -> %s, child pid %s", source, output, process.pid)
        self.process, self.run_folders, self.current, self.tail = process, (source, output), None, []
        self.lines = lines = queue.Queue()

        def pump():  # no widget calls here: this is not the main thread
            for line in process.stdout:
                lines.put(line.rstrip())
            lines.put(process.wait())

        threading.Thread(target=pump, daemon=True).start()
        self.progress.pack(side="left", padx=8, before=self.progress_label)
        self.progress.configure(value=0)
        self.batch, self.since = "", None
        self.progress_label.configure(text="시작하는 중")
        self.refresh()
        self._show_review()
        self._poll(lines)

    def _poll(self, lines):
        if lines is not self.lines:
            return  # that run is over
        while not lines.empty():
            item = lines.get()
            if isinstance(item, int):
                self._finish(item)
                return
            if item.startswith(PROGRESS):
                self._show_progress(item)
                continue
            self.tail = [*self.tail[-200:], item]
            match = re.match(r"\[(\d+)/(\d+)\] (.+)", item)
            if match:
                self.current = match[3]
                self.batch, self.since = f"[{match[1]}/{match[2]}]", None
                self.progress.configure(value=0)
                self.progress_label.configure(text=f"{self.batch} 준비 중 · {match[3]}")
                self.refresh()
        self.root.after(100, self._poll, lines)

    def _show_progress(self, line):
        """`@progress <stage> <fraction of this video>` from the child."""
        try:
            _, stage, value = line.split()
            stage, fraction = STAGE_NAMES[stage], float(value)
        except (ValueError, KeyError):
            return
        now = time.monotonic()
        if self.since is None:
            self.since = (now, fraction)
        left = remaining(*self.since, now, fraction)
        if fraction >= STAGES["render"][1]:
            stage, estimate = "마무리 중", ""
        else:
            estimate = " · 남은 시간 계산 중" if left is None else f" · 이 영상 약 {duration(left)} 남음"
        self.progress.configure(value=fraction)
        self.progress_label.configure(text=f"{self.batch} {int(fraction * 100)}%{estimate} · {stage} · {self.current or ''}")

    def _finish(self, code):
        output = self.run_folders[1]
        self.process = self.lines = self.current = None
        self.progress.pack_forget()
        stopped = code is None
        if stopped:
            log.warning("processing stopped by the user")
        elif code:
            log.error("processing ended with exit code %s; last output:\n%s", code, "\n".join(self.tail[-40:]))
        else:
            log.info("processing finished")
        self.progress_label.configure(text="중단했습니다." if stopped else "처리가 끝났습니다.")
        self.refresh()
        if self.review:
            self.open_review(self.review["name"], self.review["source"], output)
        # A batch that reaches its summary line reports failures in the table.
        if code and not any(line.startswith("완료 ") for line in self.tail):
            messagebox.showerror("처리 실패", "\n".join(self.tail[-8:]) or f"종료 코드 {code}")

    def stop_run(self):
        process = self.process
        if not process:
            return
        if process.poll() is None:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                messagebox.showerror("중단 실패", "처리 프로세스를 끝내지 못했습니다.")
                return
        output = self.run_folders[1]
        # Unmosaicked background picture and half-written renders of the killed job.
        leftovers = [*output.glob(".jo-work/*/background.npy"), *output.glob("*.mp4.part.mp4")]
        for attempt in range(20):
            remaining = []
            for path in leftovers:
                try:
                    path.unlink(missing_ok=True)
                except OSError:  # a dying child may hold it for a moment
                    remaining.append(path)
            leftovers = remaining
            if not leftovers:
                break
            time.sleep(.1)
        self._finish(None)
        if leftovers:
            messagebox.showwarning("삭제 실패", "아래 파일을 직접 지우세요.\n" + "\n".join(map(str, leftovers)))

    def close(self):
        if self.process:
            if not messagebox.askyesno("처리 중", "처리를 중단하고 닫을까요?"):
                return
            self.stop_run()
            if self.process:
                return
        self._stop_play()
        self._drop_review()
        self.root.destroy()

    # ---- review tab ----

    def _build_review(self):
        tab = self.review_tab
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(1, weight=1)

        top = ttk.Frame(tab)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.approve_button = self._primary(top, "승인", self.approve)
        self.approve_button.pack(side="right")
        self.render_button = ttk.Button(top, text="다시 렌더", command=self.rerender)
        self.render_button.pack(side="right", padx=6)
        self.reason_label = ttk.Label(top, style="Error.TLabel")
        self.reason_label.pack(side="right", padx=6)
        self.count_label = ttk.Label(top)
        self.count_label.pack(side="left")

        left = ttk.Frame(tab, style="Panel.TFrame", padding=8)
        left.grid(row=1, column=0, rowspan=4, sticky="nsew", padx=(0, 8))
        left.rowconfigure(2, weight=1)
        self.span_title = ttk.Label(left, style="Panel.TLabel")
        self.span_title.grid(row=0, column=0, sticky="w")
        self.span_note = ttk.Label(left, style="Panel.TLabel", wraplength=300)
        self.span_note.grid(row=1, column=0, sticky="w", pady=(2, 6))
        self.spans_view = ttk.Treeview(left, columns=("reason", "time", "done"), show="headings", selectmode="browse")
        for key, text, width in (("reason", "이유", 160), ("time", "시간", 120), ("done", "확인함", 56)):
            self.spans_view.heading(key, text=text, anchor="w")
            self.spans_view.column(key, width=width, stretch=False)
        self.spans_view.tag_configure("checked", background=CHECKED)
        self.spans_view.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(left, command=self.spans_view.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        self.spans_view.configure(yscrollcommand=scroll.set)
        self.spans_view.bind("<<TreeviewSelect>>", self._span_picked)
        self.spans_view.bind("<ButtonRelease-1>", self._span_clicked)
        self.spans_view.bind("<space>", lambda _e: self.selected is not None and self._toggle_checked(self.selected))

        self.canvas = tk.Canvas(tab, bg=VIEWER, highlightthickness=0, width=200, height=200)
        self.canvas.grid(row=1, column=1, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._draw())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)

        controls = ttk.Frame(tab)
        controls.grid(row=2, column=1, sticky="ew", pady=4)
        controls.columnconfigure(3, weight=1)
        self.view_mode, self.edit_mode = tk.StringVar(value="span"), tk.StringVar(value="")
        previous = ttk.Button(controls, text="이전", width=6, command=lambda: self._step(-1))
        self.play_button = ttk.Button(controls, text="재생", width=6, command=self._toggle_play)
        following = ttk.Button(controls, text="다음", width=6, command=lambda: self._step(1))
        self.slider = ttk.Scale(controls, from_=0, to=1, command=self._slid)
        for column, widget in enumerate((previous, self.play_button, following)):
            widget.grid(row=0, column=column, padx=(0, 4))
        self.slider.grid(row=0, column=3, sticky="ew", padx=6)
        self.time_label = ttk.Label(controls, width=30, anchor="e")
        self.time_label.grid(row=0, column=4)

        tools = ttk.Frame(tab)
        tools.grid(row=3, column=1, sticky="ew")
        modes = [ttk.Radiobutton(tools, text=text, variable=self.view_mode, value=value, command=self._mode_changed)
                 for text, value in (("구간만", "span"), ("전체 영상", "all"))]
        player = ttk.Button(tools, text="플레이어로 열기", command=self._open_player)
        add = ttk.Checkbutton(tools, text="상자 추가", style="Toolbutton", variable=self.edit_mode, onvalue="add", offvalue="")
        erase = ttk.Checkbutton(tools, text="상자 지우기", style="Toolbutton", variable=self.edit_mode,
                                onvalue="remove", offvalue="")
        self.confirm_button = confirm = self._primary(tools, "확인하고 다음", self._confirm_next)
        for widget in (*modes, player):
            widget.pack(side="left", padx=(0, 8))
        confirm.pack(side="right")
        erase.pack(side="right", padx=8)
        add.pack(side="right")
        self.review_widgets = [previous, self.play_button, following, self.slider, *modes, player, add, erase, confirm]

        bottom = ttk.Frame(tab)
        bottom.grid(row=4, column=1, sticky="ew", pady=(4, 0))
        self.status_label = ttk.Label(bottom)
        self.status_label.pack(anchor="w")
        self.timeline = tk.Canvas(bottom, bg=TIMELINE, height=48, highlightthickness=0)
        self.timeline.pack(fill="x", pady=(4, 0))
        self.timeline.bind("<Configure>", lambda _e: self._draw_timeline())
        self.timeline.bind("<Button-1>", self._timeline_click)

    def _drop_review(self):
        if self.review:
            self._stop_play()
            self.review["frames_reader"].close()
            self.review = self.image = self.selected = None
            self._show_review()

    def open_review(self, name, source, output):
        previous = self.review if self.review and self.review["name"] == name else None
        frame = self.frame if previous else None
        key = _span_key(previous["spans"][self.selected]) if previous and self.selected is not None else None
        self._drop_review()
        stem = Path(name).stem
        video, faces_path = output / f"{stem}.mp4", output / f"{stem}.faces.json"
        meta = _load_json(output / f"{stem}.meta.json")
        manual_path, review_path = output / f"{stem}.manual.json", output / f"{stem}.review.json"
        try:
            row = _load_json(output / "STATUS.json").get("videos", {}).get(name, {})
            if (row.get("status") == "failed" or not video.is_file() or not faces_path.is_file()
                    or meta.get("faces_sha256") != sha256(faces_path)):
                raise ValueError("처리 결과가 완전하지 않습니다. 다시 처리하세요.")
            if meta.get("output_sha256") != sha256(video):
                raise ValueError("출력 영상이 렌더한 뒤에 바뀌었습니다. 다시 처리하세요.")
            faces = _load_json(faces_path)
            manual = load_manual(manual_path) if manual_path.is_file() else None
            if manual and (manual["input_sha256"], manual["faces_sha256"]) != (meta["input_sha256"], meta["faces_sha256"]):
                if not messagebox.askyesno(
                        "보정 파일이 맞지 않음", f"{manual_path.name}은 지금과 다른 영상 또는 검출 결과에서 만든 것입니다.\n\n"
                        "이 파일을 .bak 이름으로 바꾸고 빈 상태에서 시작할까요?\n'아니요'를 누르면 이 영상을 열지 않습니다.",
                        default="no"):
                    return False
                self._revoke_release(output, name)
                _set_aside(manual_path)
                manual = None
            manual = manual or {"input_sha256": meta["input_sha256"], "faces_sha256": meta["faces_sha256"],
                                "add": [], "remove": [], "approved": False}
            count, width, height, fps = meta["frames"], meta["width"], meta["height"], meta["fps"] or 30.0
            boxes = apply_corrections(faces, manual, count, width, height)
            spans = suspect_spans(faces, count, fps, meta.get("scene_breaks", []), width=width, height=height,
                                  score=self.settings.review_score, ignore_edge=self.settings.review_ignore_edge)
            spans.sort(key=lambda span: (span["start"], span["end"]))  # reviewed front to back
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("검수할 수 없음", f"{name}\n{exc}")
            return False
        saved = _load_json(review_path)
        same = saved.get("faces_sha256") == meta["faces_sha256"] and saved.get("render") == meta.get("render")
        checked = set(saved.get("checked", [])) if same else set()
        self.review = {"name": name, "source": source, "output": output, "video": video, "faces": faces, "meta": meta,
                       "manual": manual, "manual_path": manual_path, "review_path": review_path, "boxes": boxes,
                       "spans": spans, "checked": checked, "count": count, "size": (width, height), "fps": fps,
                       "frames_reader": Frames(video)}
        if saved and not same:
            self._save_checked()
        self.status_label.configure(text="")
        keys = [_span_key(span) for span in spans]
        self.selected = keys.index(key) if key in keys else (0 if spans else None)
        start = spans[self.selected]["start"] if self.selected is not None else 0
        self.frame = start if frame is None else min(frame, count - 1)
        if frame is not None and self.selected is not None and self.view_mode.get() == "span":
            low, high = self._bounds()
            self.frame = max(low, min(high, self.frame))
        self._show_review()
        self._show(self.frame)
        return True

    def _show_review(self):
        """Redraw everything except the video frame."""
        review, running = self.review, self.process is not None
        active = bool(review) and not running
        for widget in (*self.review_widgets, self.render_button):
            _enable(widget, active)
        _enable(self.confirm_button, active and self._rendered())
        self.spans_view.delete(*self.spans_view.get_children())
        if not review:
            self.count_label.configure(text="작업 목록에서 영상을 골라 검수하기를 누르세요.")
            self.span_title.configure(text="확인할 구간")
            for label in (self.reason_label, self.span_note, self.time_label, self.status_label):
                label.configure(text="")
            _enable(self.approve_button, False)
            self.canvas.delete("all")
            self.timeline.delete("all")
            return
        spans, fps = review["spans"], review["fps"]
        done = [_span_key(span) in review["checked"] for span in spans]
        for number, span in enumerate(spans):
            self.spans_view.insert("", "end", iid=str(number), tags=("checked",) if done[number] else (), values=(
                ", ".join(REASONS[r] for r in span["reasons"]),
                f"{_clock(span['start'] / fps)} - {_clock(span['end'] / fps)}", "확인" if done[number] else ""))
        if self.selected is not None:
            self.spans_view.selection_set(str(self.selected))
            self.spans_view.see(str(self.selected))
        approved = review["manual"].get("approved") is True
        self.count_label.configure(text=f"{review['name']}    {len(spans)}곳 중 {sum(done)}곳 확인"
                                        f"{'    승인함' if approved else ''}")
        none = "" if any(review["faces"].values()) else "    검출 0건"
        self.span_title.configure(text=f"확인할 구간 {len(spans)}곳{none}")
        self.span_note.configure(text=f"점수 {self.settings.review_score} 미만이거나 앞 프레임과 상자 수가 다른 곳")
        reason = approval_reason(review["manual"], review["meta"], sum(done), len(spans))
        if review["meta"].get("render") != render_spec(self.settings):
            reason = "가리는 설정이 바뀌었습니다. 다시 렌더해야 승인할 수 있습니다."
        if running:
            reason = "처리 중에는 검수할 수 없습니다."
        self.reason_label.configure(text=reason or "")
        _enable(self.approve_button, not reason)
        self._draw_timeline()

    def _rendered(self):
        """Whether the pixels on screen already reflect the corrections."""
        return corrections_sha(self.review["manual"]) == self.review["meta"].get("rendered_corrections_sha256")

    def _bounds(self):
        if self.view_mode.get() == "span" and self.selected is not None:
            span = self.review["spans"][self.selected]
            return span["start"], span["end"]
        return 0, self.review["count"] - 1

    def _show(self, frame):
        review = self.review
        if not review or self.process:
            return
        self.frame = max(0, min(review["count"] - 1, frame))
        self.image = review["frames_reader"].read(self.frame)
        low, high = self._bounds()
        self.syncing = True
        self.slider.configure(from_=low, to=max(high, low + 1))
        self.slider.set(self.frame)
        self.syncing = False
        self.time_label.configure(text=f"{_clock(self.frame / review['fps'])}  프레임 {self.frame} / {review['count'] - 1}")
        self._draw()
        self._draw_timeline()

    def _view(self):
        return max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())

    def _draw(self):
        self.canvas.delete("all")
        review = self.review
        if not review:
            return
        video, view = review["size"], self._view()
        if self.image is None:
            self.canvas.create_text(view[0] / 2, view[1] / 2, text="이 프레임을 읽지 못했습니다.", fill="white")
            return
        left, top, width, height = _fit(video, view)
        small = cv2.resize(self.image, (max(1, round(width)), max(1, round(height))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".ppm", small)
        if not ok:
            return
        self.photo = tk.PhotoImage(data=encoded.tobytes())  # kept on self or Tk drops the picture
        self.canvas.create_image(round(left), round(top), image=self.photo, anchor="nw")
        for item in review["boxes"].get(self.frame, []):
            x1, y1, x2, y2 = item["box"]
            color = {"detected": LOW, "manual": MANUAL}.get(item.get("source"), COUNT)
            self.canvas.create_rectangle(*video_to_canvas((x1, y1), video, view), *video_to_canvas((x2, y2), video, view),
                                         outline=color, width=2)

    def _draw_timeline(self):
        line = self.timeline
        line.delete("all")
        review = self.review
        if not review:
            return
        width, count = line.winfo_width(), review["count"]
        line.create_rectangle(0, 10, width, 38, fill=TRACK, width=0)
        line.create_line(0, 44, width, 44, fill=LINE)
        for number, span in enumerate(review["spans"]):
            x1 = span["start"] / count * width
            x2 = max(x1 + 3, (span["end"] + 1) / count * width)
            color = CHECKED if _span_key(span) in review["checked"] else (LOW if "low_score" in span["reasons"] else COUNT)
            top, bottom = (6, 42) if number == self.selected else (14, 34)
            line.create_rectangle(x1, top, x2, bottom, fill=color, width=0)
        x = (self.frame + .5) / count * width
        line.create_line(x, 2, x, 46, fill="white", width=2)

    def _timeline_click(self, event):
        review = self.review
        if not review or self.process:
            return
        self._stop_play()
        frame = int(event.x / max(1, self.timeline.winfo_width()) * review["count"])
        slack = review["count"] * 4 / max(1, self.timeline.winfo_width())  # 4 px
        hits = [n for n, s in enumerate(review["spans"]) if s["start"] - slack <= frame <= s["end"] + slack]
        if hits:
            self._select_span(min(hits, key=lambda n: review["spans"][n]["end"] - review["spans"][n]["start"]))
        elif self.view_mode.get() == "all":
            self._show(frame)

    def _select_span(self, number):
        self._stop_play()
        self.selected = number
        self.spans_view.selection_set(str(number))
        self.spans_view.see(str(number))
        self._show(self.review["spans"][number]["start"])

    def _span_picked(self, _event):
        chosen = self.spans_view.selection()
        if chosen and self.review and int(chosen[0]) != self.selected:
            self._select_span(int(chosen[0]))

    def _span_clicked(self, event):
        row = self.spans_view.identify_row(event.y)
        if row and self.spans_view.identify_column(event.x) == "#3":
            self._toggle_checked(int(row))

    def _toggle_checked(self, number):
        if not self.review or self.process:
            return
        key = _span_key(self.review["spans"][number])
        if key not in self.review["checked"] and not self._rendered():
            return
        self.review["checked"] ^= {key}
        self._save_checked()
        self._show_review()

    def _save_checked(self):
        _write_json_atomic(self.review["review_path"], {"faces_sha256": self.review["meta"]["faces_sha256"],
                                                        "render": self.review["meta"].get("render"),
                                                        "checked": sorted(self.review["checked"])})

    def _confirm_next(self):
        if not self.review or self.process or self.selected is None or not self._rendered():
            return
        spans, checked = self.review["spans"], self.review["checked"]
        checked.add(_span_key(spans[self.selected]))
        self._save_checked()
        order = [*range(self.selected + 1, len(spans)), *range(self.selected)]
        following = next((n for n in order if _span_key(spans[n]) not in checked), self.selected)
        self._show_review()
        self._select_span(following)

    def _mode_changed(self):
        self._stop_play()
        if self.review:
            low, high = self._bounds()
            self._show(max(low, min(high, self.frame)))

    def _step(self, delta):
        if self.review:
            self._stop_play()
            low, high = self._bounds()
            self._show(max(low, min(high, self.frame + delta)))

    def _slid(self, value):
        if self.review and not self.syncing:
            self._stop_play()
            low, high = self._bounds()
            self._show(max(low, min(high, round(float(value)))))

    def _toggle_play(self):
        if self.play_job:
            self._stop_play()
        elif self.review and not self.process:
            low, high = self._bounds()
            if not low <= self.frame < high:
                self._show(low)
            self.play_button.configure(text="정지")
            self.play_job = self.root.after(1, self._tick)

    def _tick(self):
        high = self._bounds()[1]
        if self.frame >= high:
            self._stop_play()
            return
        started = time.perf_counter()
        self._show(self.frame + 1)  # ponytail: no frame dropping, slow machines play below real speed
        delay = 1000 / self.review["fps"] - (time.perf_counter() - started) * 1000
        self.play_job = self.root.after(max(1, int(delay)), self._tick)

    def _stop_play(self):
        if self.play_job:
            self.root.after_cancel(self.play_job)
            self.play_job = None
            self.play_button.configure(text="재생")

    def _open_player(self):
        if self.review:
            os.startfile(self.review["video"])

    def _edit_range(self):
        """The selected span if the current frame is in it, otherwise one second from here."""
        review = self.review
        if self.selected is not None:
            span = review["spans"][self.selected]
            if span["start"] <= self.frame <= span["end"]:
                return span["start"], span["end"]
        return self.frame, min(review["count"] - 1, self.frame + max(1, round(review["fps"])) - 1)

    def _press(self, event):
        if not self.review or self.process or not self.edit_mode.get():
            return
        self._stop_play()
        if self.edit_mode.get() == "add":
            self.drag = (event.x, event.y)
            return
        x, y = canvas_to_video((event.x, event.y), self.review["size"], self._view())
        hits = [b for b in self.review["boxes"].get(self.frame, [])
                if b["box"][0] <= x <= b["box"][2] and b["box"][1] <= y <= b["box"][3]]
        if not hits:
            return
        clicked = min(hits, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
        first, last = self._edit_range()
        changed = remove_box(self.review["manual"], self.review["faces"], clicked, self.frame, first, last)
        what = "상자를 지웠습니다"
        if clicked.get("source") == "manual":  # a drawn box goes away over the whole range it was added to
            gone = [e for e in self.review["manual"]["add"] if e not in changed["add"]]
            if gone:
                first, last = min(e["from"] for e in gone), max(e["to"] for e in gone)
            what = "직접 그린 상자를 지웠습니다"
        self._apply(changed, first, last, what)

    def _motion(self, event):
        if self.drag:
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*self.drag, event.x, event.y, outline=MANUAL, width=2, tags="drag")

    def _release(self, event):
        start, self.drag = self.drag, None
        if not start or not self.review or self.process:
            return
        video, view = self.review["size"], self._view()
        (ax, ay), (bx, by) = (canvas_to_video(p, video, view) for p in (start, (event.x, event.y)))
        x1, x2 = (max(0, min(video[0], v)) for v in sorted((ax, bx)))
        y1, y2 = (max(0, min(video[1], v)) for v in sorted((ay, by)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            self.canvas.delete("drag")
            return
        first, last = self._edit_range()
        self._apply(add_box(self.review["manual"], first, last, [x1, y1, x2, y2]), first, last, "상자를 추가했습니다")

    def _apply(self, changed, first, last, what):
        review = self.review
        try:
            boxes = apply_corrections(review["faces"], changed, review["count"], *review["size"])
            _write_json_atomic(review["manual_path"], changed)
            self._revoke_release(review["output"], review["name"])
        except (OSError, ValueError) as exc:
            messagebox.showerror("저장 실패", str(exc))
            return
        review["manual"], review["boxes"] = changed, boxes
        # A span whose boxes changed has to be looked at again.
        review["checked"] -= {_span_key(s) for s in review["spans"] if s["start"] <= last and s["end"] >= first}
        self._save_checked()
        self.status_label.configure(text=f"{what}: 프레임 {first}-{last} "
                                         f"({_clock(first / review['fps'])} - {_clock(last / review['fps'])})")
        self._show_review()
        self._draw()
        self.refresh()

    def _revoke_release(self, output, name):
        """STATUS.json is the release gate: an edit must not leave it open until the next run."""
        path = output / "STATUS.json"
        status = _load_json(path)
        row = status.get("videos", {}).get(name, {})
        if row.get("releasable"):
            row.update(releasable=False, status="review_required")
            status["releasable"] = False
            _write_json_atomic(path, status)

    def rerender(self):
        if self.review and not self.process:
            self.start_run((self.review["source"], self.review["output"]))

    def approve(self):
        review = self.review
        if not review or self.process or str(self.approve_button["state"]) == "disabled":
            return
        if (not any(review["faces"].values()) or not any(review["boxes"].values())) and not messagebox.askyesno(
                "가리는 상자 없음", "이 영상에는 가릴 상자가 없습니다(검출 0건이거나 모두 지움).\n\n"
                "출력 영상 전체를 처음부터 끝까지 보았습니까? '예'를 누르면 승인합니다.", default="no"):
            return
        changed = {**review["manual"], "approved": True}
        _write_json_atomic(review["manual_path"], changed)
        review["manual"] = changed
        # The batch renders nothing new here; it updates STATUS.json.
        self.start_run((review["source"], review["output"]), save_form=False)


def run() -> int:
    start_log("gui")
    try:
        root = tk.Tk()
        App(root)
        root.mainloop()
    except Exception:
        log.exception("window stopped")
        raise
    log.info("window closed")
    return 0
