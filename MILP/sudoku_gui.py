# -*- coding: utf-8 -*-
"""
sudoku_gui.py
=============
GUI (Tkinter) สำหรับสร้างปริศนาซูโดกุด้วยวิธีการในบทความ:

    Ates, T., & Cavdur, F. (2025). Sudoku puzzle generation using
    mathematical programming and heuristics. Expert Systems With
    Applications, 282, 127710.

สิ่งที่โปรแกรมนี้ทำ:
  1. สร้างโมเดล MILP ตามสมการ (1)-(5) และ (9)-(22) ของบทความ ทีละสมการ
     พร้อมพิมพ์ log อธิบายทุกขั้นตอนลงในหน้าจอ (ดู sudoku_core.py)
  2. แก้โมเดลด้วย CBC solver (ผ่านไลบรารี PuLP) เพื่อได้ทั้ง "ตารางคำตอบ"
     และ "ชุดช่องที่จะแสดงเป็นโจทย์" พร้อมกันในครั้งเดียว
  3. ตรวจสอบว่าโจทย์ที่ได้มี Unique Solution หรือไม่ด้วย Backtracking
     search ถ้ายังไม่ unique จะทยอยเพิ่มเบาะแสจนกว่าจะ unique
     (แนวคิดตรงกับ Algorithm 2 เฟส 2 ของบทความ)
  4. แสดงผลลัพธ์เป็นตารางโจทย์ / เฉลย พร้อมสรุปสถิติ

วิธีติดตั้งก่อนใช้งาน:
    pip install pulp
    (ถ้าใช้ Linux และยังไม่มี tkinter: sudo apt-get install python3-tk)

วิธีรัน:
    python sudoku_gui.py
"""

import queue
import random
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

import sudoku_core as sc

N = sc.N
CELL = 40                    # ขนาดพิกเซลต่อ 1 ช่อง บน canvas
GRID_PIX = CELL * N          # ขนาด canvas ทั้งหมด (px)

PRESETS = {
    "เร็ว (แนะนำสำหรับทดสอบ) — S-2433": dict(crs_min=2, crs_max=4, k_min=3, k_max=3),
    "ง่าย (Easy) — ตามบทความ Fig.4":     dict(crs_min=5, crs_max=5, k_min=5, k_max=5),
    "ปานกลาง (Medium) — ตามบทความ Fig.3": dict(crs_min=4, crs_max=4, k_min=4, k_max=4),
    "ยาก (Hard) — ตามบทความ Fig.2":       dict(crs_min=3, crs_max=6, k_min=3, k_max=3),
    "กำหนดเอง (Custom)": None,
}
PRESET_NAMES = list(PRESETS.keys())
DEFAULT_PRESET = PRESET_NAMES[0]


class SudokuGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(
            "Sudoku Puzzle Generator — Mathematical Programming "
            "(Ates & Cavdur, 2025)"
        )
        self.root.geometry("1180x820")
        self.root.minsize(1050, 720)

        self.msg_queue = queue.Queue()
        self.worker_running = False

        self.last_solution = None
        self.last_puzzle = None
        self.last_shown = None

        # --- state used for the live "while computing" animations ---
        self.known_cells = set()      # (i,j) already drawn with a REAL value
        self.pulse_active = False     # True while the MILP solver is running
        self.pending_after_ids = []   # scheduled root.after() ids we may need to cancel

        self._build_layout()
        self._apply_preset(DEFAULT_PRESET)
        self._reset_canvas(self.puzzle_canvas)
        self._reset_canvas(self.solution_canvas)

        self.root.after(80, self._poll_queue)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_layout(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        title = ttk.Label(
            outer,
            text="ตัวสร้างปริศนาซูโดกุด้วย Mathematical Programming (Eq.1-5, 9-22) "
                 "+ ตรวจสอบ Unique Solution ด้วย Backtracking",
            font=("Helvetica", 13, "bold"),
        )
        title.pack(anchor="w", pady=(0, 8))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)

        # ---------------- left: control panel ----------------
        control = ttk.LabelFrame(body, text="พารามิเตอร์", padding=10)
        control.pack(side="left", fill="y", padx=(0, 10))
        self._build_control_panel(control)

        # ---------------- right: grids + log ----------------
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        grids_frame = ttk.Frame(right)
        grids_frame.pack(side="top", fill="x")

        puzzle_box = ttk.LabelFrame(grids_frame, text="โจทย์ปริศนา (Puzzle)", padding=6)
        puzzle_box.pack(side="left", padx=(0, 10))
        self.puzzle_canvas = tk.Canvas(
            puzzle_box, width=GRID_PIX, height=GRID_PIX, bg="white",
            highlightthickness=0,
        )
        self.puzzle_canvas.pack()

        solution_box = ttk.LabelFrame(grids_frame, text="เฉลย (Solution)", padding=6)
        solution_box.pack(side="left")
        self.solution_canvas = tk.Canvas(
            solution_box, width=GRID_PIX, height=GRID_PIX, bg="white",
            highlightthickness=0,
        )
        self.solution_canvas.pack()

        stats_box = ttk.LabelFrame(grids_frame, text="สรุปผล", padding=6)
        stats_box.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.stats_label = ttk.Label(
            stats_box, text="ยังไม่ได้สร้างปริศนา", justify="left", anchor="nw",
            font=("Consolas", 9),
        )
        self.stats_label.pack(fill="both", expand=True)

        log_box = ttk.LabelFrame(
            right, text="บันทึกกระบวนการสร้าง (ทีละสมการ / ทีละขั้นตอน)", padding=6
        )
        log_box.pack(side="top", fill="both", expand=True, pady=(10, 0))
        self.log_text = scrolledtext.ScrolledText(
            log_box, wrap="word", font=("Consolas", 9), state="disabled"
        )
        self.log_text.pack(fill="both", expand=True)

    def _build_control_panel(self, parent):
        row = 0

        ttk.Label(parent, text="ระดับความยาก:").grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        self.preset_var = tk.StringVar(value=DEFAULT_PRESET)
        preset_combo = ttk.Combobox(
            parent, textvariable=self.preset_var, values=PRESET_NAMES,
            state="readonly", width=32,
        )
        preset_combo.grid(row=row, column=0, columnspan=2, sticky="we", pady=(0, 8))
        preset_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_preset(self.preset_var.get()))
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=6)
        row += 1

        # combined row/col/box bound (Eq.9-11 ใช้ค่าเดียวกันทั้งสามแบบย่อ
        # เหมือนที่บทความทำใน Section 4)
        ttk.Label(parent, text="จำนวนช่องที่แสดง ต่อแถว/คอลัมน์/ตารางย่อย").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        self.crs_min_var = tk.StringVar()
        self.crs_max_var = tk.StringVar()
        ttk.Label(parent, text="ขั้นต่ำ (min)").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.crs_min_var, width=8).grid(row=row, column=1, sticky="e")
        row += 1
        ttk.Label(parent, text="ขั้นสูง (max)").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.crs_max_var, width=8).grid(row=row, column=1, sticky="e")
        row += 1

        self.advanced_var = tk.BooleanVar(value=False)
        adv_chk = ttk.Checkbutton(
            parent, text="แยกขอบเขต แถว/คอลัมน์/ตารางย่อย (Advanced, Eq.9-11)",
            variable=self.advanced_var, command=self._toggle_advanced,
        )
        adv_chk.grid(row=row, column=0, columnspan=2, sticky="w", pady=(4, 0))
        row += 1

        self.advanced_frame = ttk.Frame(parent)
        self.advanced_frame.grid(row=row, column=0, columnspan=2, sticky="we")
        self.row_min_var, self.row_max_var = tk.StringVar(), tk.StringVar()
        self.col_min_var, self.col_max_var = tk.StringVar(), tk.StringVar()
        self.box_min_var, self.box_max_var = tk.StringVar(), tk.StringVar()
        specs = [
            ("แถว (Eq.9) min/max", self.row_min_var, self.row_max_var),
            ("คอลัมน์ (Eq.10) min/max", self.col_min_var, self.col_max_var),
            ("ตารางย่อย (Eq.11) min/max", self.box_min_var, self.box_max_var),
        ]
        for r, (label, vmin, vmax) in enumerate(specs):
            ttk.Label(self.advanced_frame, text=label, font=("Helvetica", 8)).grid(
                row=r * 2, column=0, columnspan=2, sticky="w"
            )
            ttk.Entry(self.advanced_frame, textvariable=vmin, width=6).grid(row=r * 2 + 1, column=0, sticky="w")
            ttk.Entry(self.advanced_frame, textvariable=vmax, width=6).grid(row=r * 2 + 1, column=1, sticky="w")
        self.advanced_frame.grid_remove()
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=6)
        row += 1

        ttk.Label(parent, text="จำนวนครั้งที่แต่ละเลข (1-9) ต้องปรากฏในโจทย์ (Eq.16)").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        self.k_min_var = tk.StringVar()
        self.k_max_var = tk.StringVar()
        ttk.Label(parent, text="ขั้นต่ำ (min)").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.k_min_var, width=8).grid(row=row, column=1, sticky="e")
        row += 1
        ttk.Label(parent, text="ขั้นสูง (max)").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.k_max_var, width=8).grid(row=row, column=1, sticky="e")
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=6)
        row += 1

        ttk.Label(parent, text="จำนวน givens เริ่มต้นแบบสุ่ม (Eq.5)").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        self.n_seed_var = tk.StringVar(value="5")
        ttk.Entry(parent, textvariable=self.n_seed_var, width=8).grid(row=row, column=0, sticky="w")
        row += 1

        ttk.Label(parent, text="เวลาจำกัดของ solver (วินาที)").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        self.time_limit_var = tk.StringVar(value="90")
        ttk.Entry(parent, textvariable=self.time_limit_var, width=8).grid(row=row, column=0, sticky="w")
        row += 1

        ttk.Label(parent, text="Random seed (ว่าง = สุ่มทุกครั้ง)").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        self.rand_seed_var = tk.StringVar(value="")
        ttk.Entry(parent, textvariable=self.rand_seed_var, width=10).grid(row=row, column=0, sticky="w")
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=8)
        row += 1

        self.generate_btn = ttk.Button(
            parent, text="▶ สร้างปริศนา (Generate)", command=self._on_generate
        )
        self.generate_btn.grid(row=row, column=0, columnspan=2, sticky="we")
        row += 1

        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.grid(row=row, column=0, columnspan=2, sticky="we", pady=(8, 0))
        row += 1

        self.status_var = tk.StringVar(value="พร้อมทำงาน")
        ttk.Label(parent, textvariable=self.status_var, foreground="#555").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        row += 1

        for c in range(2):
            parent.grid_columnconfigure(c, weight=1)

    def _toggle_advanced(self):
        if self.advanced_var.get():
            self.advanced_frame.grid()
        else:
            self.advanced_frame.grid_remove()

    def _apply_preset(self, name):
        cfg = PRESETS.get(name)
        if cfg is None:  # Custom -> leave fields untouched
            return
        self.crs_min_var.set(str(cfg["crs_min"]))
        self.crs_max_var.set(str(cfg["crs_max"]))
        self.k_min_var.set(str(cfg["k_min"]))
        self.k_max_var.set(str(cfg["k_max"]))
        self.row_min_var.set(str(cfg["crs_min"]))
        self.row_max_var.set(str(cfg["crs_max"]))
        self.col_min_var.set(str(cfg["crs_min"]))
        self.col_max_var.set(str(cfg["crs_max"]))
        self.box_min_var.set(str(cfg["crs_min"]))
        self.box_max_var.set(str(cfg["crs_max"]))

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _reset_canvas(self, canvas):
        """ล้าง canvas ทั้งหมดแล้ววาดเฉพาะเส้นตาราง 9x9 (ไม่มีตัวเลข)"""
        canvas.delete("all")
        for i in range(N + 1):
            width = 3 if i % 3 == 0 else 1
            canvas.create_line(0, i * CELL, GRID_PIX, i * CELL, width=width, tags="gridlines")
            canvas.create_line(i * CELL, 0, i * CELL, GRID_PIX, width=width, tags="gridlines")

    def _set_cell(self, canvas, i, j, value, given=True, tag_extra=None):
        """วาด/แก้ไขตัวเลขในช่อง (i,j) เพียงช่องเดียว โดยไม่รบกวนช่องอื่น
        given=True -> ตัวหนา สีน้ำเงิน (เป็นเบาะแสที่แสดงในโจทย์)
        given=False -> ตัวปกติ สีเทาเข้ม (คำตอบที่ยังไม่ได้แสดงในโจทย์)
        """
        cell_tag = f"c{i}_{j}"
        canvas.delete(cell_tag)
        if not value:
            return
        color = "#1a4fa0" if given else "#333333"
        weight = "bold" if given else "normal"
        tags = (cell_tag,) if tag_extra is None else (cell_tag, tag_extra)
        canvas.create_text(
            j * CELL + CELL / 2, i * CELL + CELL / 2,
            text=str(value), font=("Helvetica", 15, weight), fill=color,
            tags=tags,
        )

    def _clear_cell(self, canvas, i, j):
        canvas.delete(f"c{i}_{j}")

    # ---- "กำลังคำนวณ" pulse animation (แสดงระหว่าง solver ทำงานจริง) -----
    def _start_pulse(self):
        self.pulse_active = True
        self._pulse_tick()

    def _pulse_tick(self):
        if not self.pulse_active:
            return
        self.solution_canvas.delete("pulse")
        empties = [
            (i, j) for i in range(N) for j in range(N) if (i, j) not in self.known_cells
        ]
        for (i, j) in random.sample(empties, k=min(7, len(empties))) if empties else []:
            v = random.randint(1, 9)
            self.solution_canvas.create_text(
                j * CELL + CELL / 2, i * CELL + CELL / 2,
                text=str(v), font=("Helvetica", 15), fill="#c7c7c7",
                tags="pulse",
            )
        job = self.root.after(140, self._pulse_tick)
        self.pending_after_ids.append(job)

    def _stop_pulse(self):
        self.pulse_active = False
        self.solution_canvas.delete("pulse")

    def _cancel_pending_animations(self):
        for job in self.pending_after_ids:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        self.pending_after_ids = []
        self.pulse_active = False

    # ------------------------------------------------------------------
    # Logging helpers (thread-safe via queue)
    # ------------------------------------------------------------------
    def _log_from_thread(self, message):
        self.msg_queue.put(("log", message))

    def _append_log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Generate button handler
    # ------------------------------------------------------------------
    def _on_generate(self):
        if self.worker_running:
            return
        try:
            params = self._read_params()
        except ValueError as exc:
            messagebox.showerror("ค่าพารามิเตอร์ไม่ถูกต้อง", str(exc))
            return

        self._cancel_pending_animations()
        self.known_cells = set()

        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self.stats_label.configure(text="กำลังคำนวณ ...")
        self._reset_canvas(self.puzzle_canvas)
        self._reset_canvas(self.solution_canvas)

        self.generate_btn.configure(state="disabled")
        self.status_var.set("กำลังสร้างโมเดล MILP ...")
        self.progress.start(12)
        self.worker_running = True

        thread = threading.Thread(target=self._worker, args=(params,), daemon=True)
        thread.start()

    def _read_params(self):
        def to_int(var, name, lo=0, hi=9):
            raw = var.get().strip()
            try:
                val = int(raw)
            except ValueError:
                raise ValueError(f"'{name}' ต้องเป็นจำนวนเต็ม (พบ: '{raw}')")
            if not (lo <= val <= hi):
                raise ValueError(f"'{name}' ต้องอยู่ระหว่าง {lo}-{hi} (พบ: {val})")
            return val

        if self.advanced_var.get():
            row_min = to_int(self.row_min_var, "แถว min")
            row_max = to_int(self.row_max_var, "แถว max")
            col_min = to_int(self.col_min_var, "คอลัมน์ min")
            col_max = to_int(self.col_max_var, "คอลัมน์ max")
            box_min = to_int(self.box_min_var, "ตารางย่อย min")
            box_max = to_int(self.box_max_var, "ตารางย่อย max")
        else:
            crs_min = to_int(self.crs_min_var, "min (แถว/คอลัมน์/ตารางย่อย)")
            crs_max = to_int(self.crs_max_var, "max (แถว/คอลัมน์/ตารางย่อย)")
            row_min = col_min = box_min = crs_min
            row_max = col_max = box_max = crs_max

        k_min = to_int(self.k_min_var, "min (จำนวนครั้งของแต่ละเลข)")
        k_max = to_int(self.k_max_var, "max (จำนวนครั้งของแต่ละเลข)")
        n_seed = to_int(self.n_seed_var, "จำนวน givens เริ่มต้น", lo=0, hi=9)

        try:
            time_limit = int(self.time_limit_var.get().strip())
            if time_limit <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("'เวลาจำกัดของ solver' ต้องเป็นจำนวนเต็มบวก")

        raw_seed = self.rand_seed_var.get().strip()
        rand_seed = int(raw_seed) if raw_seed else None

        for label, lo, hi in [("row", row_min, row_max), ("col", col_min, col_max),
                               ("box", box_min, box_max), ("k", k_min, k_max)]:
            if lo > hi:
                raise ValueError(f"ขอบเขตของ '{label}' ไม่ถูกต้อง: min ({lo}) > max ({hi})")

        return dict(
            n_min_row=row_min, n_max_row=row_max,
            n_min_col=col_min, n_max_col=col_max,
            n_min_box=box_min, n_max_box=box_max,
            n_min_k=k_min, n_max_k=k_max,
            n_seed=n_seed, time_limit=time_limit, seed=rand_seed,
        )

    # ------------------------------------------------------------------
    # Background worker (runs off the Tk main thread)
    # ------------------------------------------------------------------
    def _worker(self, params):
        try:
            self.msg_queue.put(("solving_start", None))

            mp = sc.SudokuMathProgram(log=self._log_from_thread)
            result = mp.build_and_solve(
                **params,
                on_seed=lambda cells: self.msg_queue.put(("seed", cells)),
            )

            self.msg_queue.put(("solving_end", None))

            if result is None:
                self.msg_queue.put(("error", "โมเดลไม่มีคำตอบ (infeasible) กรุณาลองผ่อนคลาย"
                                              "ขอบเขตพารามิเตอร์ (เช่น เพิ่มช่วง min-max ให้กว้างขึ้น)"))
                return

            self._log_from_thread("-" * 64)
            self._log_from_thread(
                "เริ่มขั้นตอนตรวจสอบ UNIQUE SOLUTION ด้วย Backtracking "
                "(อิงแนวคิด Algorithm 1 / Algorithm 2 ของบทความ)"
            )
            shown2, added_clues, puzzle = sc.ensure_unique(
                result["shown"], result["solution"],
                log=self._log_from_thread, seed=params.get("seed"),
            )

            stats = sc.grid_stats(shown2, is_shown_mask=True, solution=result["solution"])

            self.msg_queue.put((
                "done",
                {
                    "solution": result["solution"],
                    "initial_shown": result["shown"],   # ตรงผลลัพธ์จาก MILP ล้วนๆ (ก่อน fix-up)
                    "added_clues": added_clues,          # เบาะแสที่เพิ่มระหว่าง fix-up ตามลำดับจริง
                    "final_shown": shown2,
                    "mp_status": result["status"],
                    "mp_elapsed": result["elapsed"],
                    "mp_n_shown": result["n_shown"],
                    "stats": stats,
                },
            ))
        except ImportError as exc:
            self.msg_queue.put(("solving_end", None))
            self.msg_queue.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001 - surface any solver error to the GUI
            self.msg_queue.put(("solving_end", None))
            self.msg_queue.put(("error", f"เกิดข้อผิดพลาดระหว่างประมวลผล: {exc!r}"))

    # ------------------------------------------------------------------
    # Queue polling (runs on the Tk main thread)
    # ------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "solving_start":
                    self.status_var.set("กำลังแก้ปัญหา MILP ด้วย CBC solver ...")
                    self._start_pulse()
                elif kind == "seed":
                    self._show_seed_cells(payload)
                elif kind == "solving_end":
                    self._stop_pulse()
                elif kind == "error":
                    self._finish_worker()
                    self._append_log(f"[ERROR] {payload}")
                    messagebox.showerror("เกิดข้อผิดพลาด", payload)
                elif kind == "done":
                    self._finish_worker()
                    self._start_reveal(payload)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    def _finish_worker(self):
        self.worker_running = False
        self.progress.stop()
        self.generate_btn.configure(state="normal")
        self.status_var.set("คำนวณเสร็จแล้ว — กำลังแสดงผลลัพธ์ ...")

    # ------------------------------------------------------------------
    # ขั้นตอนแสดงตัวเลขแบบ "สด" ขณะคำนวณ / ขณะแสดงผล
    # ------------------------------------------------------------------
    def _show_seed_cells(self, cells):
        """วาดค่า Eq.(5) (givens เริ่มต้น) ที่ solver 'รู้แน่นอนแล้ว' ขึ้นจอ
        ทันทีที่ตัดสินใจได้ -- ก่อนที่ solver จะเริ่มแก้ปัญหาจริงซึ่งอาจใช้
        เวลานาน ผู้ใช้จะได้เห็นตัวเลขจริงชุดแรกปรากฏขึ้นทันที
        """
        for (i, j, k) in cells:
            i0, j0 = i - 1, j - 1
            self._set_cell(self.solution_canvas, i0, j0, k, given=True)
            self.known_cells.add((i0, j0))

    def _start_reveal(self, payload):
        """เล่นแอนิเมชันแสดงผลลัพธ์จริงเป็นขั้นตอน:
        1) เผยค่าทั้ง 81 ช่องของ 'เฉลย' + ช่องที่ MILP เลือกแสดงใน 'โจทย์'
           ทีละไม่กี่ช่องต่อครั้ง (ของจริงจาก MILP ล้วนๆ)
        2) ต่อด้วยเบาะแสที่ Backtracking เพิ่มเข้ามาระหว่างขั้นตอนยืนยัน
           Unique Solution ทีละช่องตามลำดับที่เกิดขึ้นจริง
        3) แสดงสรุปสถิติเมื่อแอนิเมชันจบ
        """
        self._reset_canvas(self.puzzle_canvas)
        self._reset_canvas(self.solution_canvas)
        self.known_cells = set()

        order = [(i, j) for i in range(N) for j in range(N)]
        random.shuffle(order)
        self.status_var.set("กำลังเปิดเผยผลลัพธ์จาก MILP ...")
        self._reveal_base_step(order, 0, payload)

    def _reveal_base_step(self, order, idx, payload):
        solution = payload["solution"]
        initial_shown = payload["initial_shown"]
        step = 4
        end = min(idx + step, len(order))
        for pos in range(idx, end):
            i, j = order[pos]
            v = solution[i][j]
            given = initial_shown[i][j]
            self._set_cell(self.solution_canvas, i, j, v, given=given)
            if given:
                self._set_cell(self.puzzle_canvas, i, j, v, given=True)
        if end < len(order):
            job = self.root.after(18, lambda: self._reveal_base_step(order, end, payload))
            self.pending_after_ids.append(job)
        else:
            self.status_var.set("กำลังเพิ่มเบาะแสเพื่อยืนยัน Unique Solution ...")
            self._reveal_clues_step(payload["added_clues"], 0, payload)

    def _reveal_clues_step(self, clues, idx, payload):
        if idx < len(clues):
            i, j = clues[idx]
            v = payload["solution"][i][j]
            self._set_cell(self.puzzle_canvas, i, j, v, given=True)
            self._set_cell(self.solution_canvas, i, j, v, given=True)
            job = self.root.after(160, lambda: self._reveal_clues_step(clues, idx + 1, payload))
            self.pending_after_ids.append(job)
        else:
            self._finalize_stats(payload)

    def _finalize_stats(self, payload):
        self.last_solution = payload["solution"]
        self.last_shown = payload["final_shown"]
        self.last_puzzle = [
            [payload["solution"][i][j] if payload["final_shown"][i][j] else 0 for j in range(N)]
            for i in range(N)
        ]

        stats = payload["stats"]
        total_shown = sum(stats["rows"])
        lines = [
            f"สถานะ MILP        : {payload['mp_status']}",
            f"เวลาแก้ MILP       : {payload['mp_elapsed']:.2f} วินาที",
            f"ช่องที่แสดง (MILP)  : {payload['mp_n_shown']}",
            f"เบาะแสที่เพิ่ม (fix) : {len(payload['added_clues'])}",
            f"ช่องที่แสดงรวมสุทธิ : {total_shown} / 81",
            "",
            f"จำนวนต่อแถว   : {stats['rows']}",
            f"จำนวนต่อคอลัมน์: {stats['cols']}",
            f"จำนวนต่อตาราง : {stats['boxes']}",
            "",
            "จำนวนครั้งที่แต่ละเลขปรากฏในโจทย์:",
        ]
        if stats["digits"]:
            for d in range(1, 10):
                lines.append(f"  เลข {d}: {stats['digits'][d]} ครั้ง")
        lines.append("")
        lines.append("ผลตรวจสอบ Backtracking: UNIQUE SOLUTION ✓")
        self.stats_label.configure(text="\n".join(lines))
        self.status_var.set("เสร็จสิ้น ✓")


def main():
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    SudokuGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()