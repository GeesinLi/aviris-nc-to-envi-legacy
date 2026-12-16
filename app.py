"""Desktop and command-line entry points for AVIRIS ENVI Converter."""
import argparse
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from converter import Options, convert, inspect_nc

LEVELS = {"自动识别": "auto", "辐亮度": "radiance", "地表反射率": "reflectance"}
GRIDS = {"自动（优先源正射）": "auto", "正射（已有网格或官方 GLT）": "ort",
         "原始 H×W（保留行列）": "native"}
CORRECTION = {"按输入类型自动决定": "auto", "运行 ENVI QUAC": "quac", "直接导出": "none"}


class App:
    def __init__(self, window):
        self.window = window
        self.queue = Queue()
        self.cancel = None
        self.closing = False
        self.settings = []
        window.title("高光谱 NC → ENVI")
        window.geometry("850x755")
        window.minsize(740, 660)
        window.configure(bg="#edf2f5")
        window.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(window)
        style.configure("TFrame", background="#f7f9fa")
        style.configure("TLabel", background="#f7f9fa", foreground="#163243")
        style.configure("TCheckbutton", background="#f7f9fa", foreground="#163243")
        style.configure("Heading.TLabel", font=("Microsoft YaHei UI", 20, "bold"))
        style.configure("Info.TLabel", foreground="#365b70")
        style.configure("TButton", padding=(10, 5))

        page = ttk.Frame(window, padding=24)
        page.pack(fill="both", expand=True, padx=12, pady=12)
        page.columnconfigure(1, weight=1)
        page.rowconfigure(14, weight=1)

        ttk.Label(page, text="高光谱 NC → ENVI", style="Heading.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(page, text="导出 .dat 和 .hdr，保留波长、数据来源和可验证的地图信息。").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(4, 16))

        self.source = tk.StringVar()
        self.target = tk.StringVar()
        self.engine = tk.StringVar()
        self.level = tk.StringVar(value=next(iter(LEVELS)))
        self.correction = tk.StringVar(value=next(iter(CORRECTION)))
        self.mask = tk.BooleanVar(value=True)
        self.grid = tk.StringVar(value=next(iter(GRIDS)))
        self.drop_bad = tk.BooleanVar(value=False)
        self.drop_empty = tk.BooleanVar(value=False)
        self.excluded = tk.StringVar()
        self.minimum_valid = tk.StringVar()
        self.report = tk.BooleanVar(value=False)
        self.summary = tk.StringVar(value="默认保留原波段并标记 BBL。可勾选剔除，直接生成清理后的数据。")
        self.path_row(page, 2, "NC 文件", self.source, self.pick_source)
        self.path_row(page, 3, "输出文件夹", self.target, self.pick_target)
        self.dropdown(page, 4, "输入类型", self.level, LEVELS)
        self.dropdown(page, 5, "大气校正", self.correction, CORRECTION)
        self.dropdown(page, 6, "空间输出", self.grid, GRIDS)
        self.path_row(page, 7, "ENVI 引擎", self.engine, self.pick_engine)
        ttk.Label(page, text="留空自动寻找本机的 taskengine.exe，直出模式无需 ENVI。", style="Info.TLabel").grid(
            row=8, column=1, columnspan=2, sticky="w", pady=(0, 6))

        flags = ttk.Frame(page)
        flags.grid(row=9, column=0, columnspan=3, sticky="ew", pady=6)
        for text, variable in [
            ("标记 BBL", self.mask), ("剔除坏、常量及占位波段", self.drop_bad),
            ("剔除全空或全零波段", self.drop_empty), ("附加 JSON 报告", self.report),
        ]:
            check = ttk.Checkbutton(flags, text=text, variable=variable)
            check.pack(side="left", padx=(0, 12))
            self.settings.append(check)
        self.edit(page, 10, "手动剔除波段", self.excluded, "原始波段号，如 3, 20-25")
        self.edit(page, 11, "最低有效率 (%)", self.minimum_valid, "留空关闭")
        ttk.Label(page, textvariable=self.summary, style="Info.TLabel", wraplength=700, justify="left").grid(
            row=12, column=0, columnspan=3, sticky="ew", pady=(4, 12))

        bar = ttk.Frame(page)
        bar.grid(row=13, column=0, columnspan=3, sticky="ew")
        self.run_button = ttk.Button(bar, text="开始转换", command=self.start)
        self.run_button.pack(side="left")
        self.stop_button = ttk.Button(bar, text="取消", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.progress = ttk.Progressbar(bar, mode="indeterminate")
        self.progress.pack(side="left", fill="x", expand=True, padx=(8, 0))

        log_frame = ttk.Frame(page)
        log_frame.grid(row=14, column=0, columnspan=3, sticky="nsew", pady=(12, 0))
        self.log = tk.Text(log_frame, height=7, wrap="word", state="disabled", bg="#ffffff",
                           fg="#163243", relief="solid", borderwidth=1, padx=10, pady=8)
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for var in (self.level, self.correction, self.grid):
            var.trace_add("write", lambda *_: self.inspect())
        window.after(100, self.poll)

    def path_row(self, parent, row, label, variable, pick):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=4)
        field = ttk.Entry(parent, textvariable=variable)
        field.grid(row=row, column=1, sticky="ew", padx=(0, 8))
        button = ttk.Button(parent, text="浏览…", command=pick)
        button.grid(row=row, column=2, sticky="e", pady=3)
        self.settings.extend((field, button))
        if variable is self.source:
            field.bind("<Return>", lambda _: self.inspect())
            field.bind("<FocusOut>", lambda _: self.inspect())

    def edit(self, parent, row, label, variable, hint):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=4)
        field = ttk.Entry(parent, textvariable=variable)
        field.grid(row=row, column=1, sticky="ew", padx=(0, 8))
        ttk.Label(parent, text=hint, style="Info.TLabel").grid(row=row, column=2, sticky="w")
        self.settings.append(field)

    def dropdown(self, parent, row, label, variable, choices):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=4)
        field = ttk.Combobox(parent, textvariable=variable, values=tuple(choices), state="readonly")
        field.grid(row=row, column=1, columnspan=2, sticky="ew", pady=3)
        self.settings.append(field)

    def pick_source(self):
        path = filedialog.askopenfilename(filetypes=[("NetCDF", "*.nc *.nc4"), ("所有文件", "*.*")])
        if path:
            self.source.set(path)
            self.target.set(str(Path(path).parent / "ENVI"))
            self.inspect()

    def pick_target(self):
        path = filedialog.askdirectory()
        if path:
            self.target.set(path)

    def pick_engine(self):
        path = filedialog.askopenfilename(filetypes=[("ENVI Task Engine", "taskengine.exe"), ("程序", "*.exe")])
        if path:
            self.engine.set(path)

    def inspect(self):
        source = self.source.get().strip()
        if not source or self.cancel:
            return
        try:
            info = inspect_nc(Path(source), LEVELS[self.level.get()])
            mode = CORRECTION[self.correction.get()]
            mode = "quac" if mode == "auto" and info["level"] == "radiance" else mode
            operation = "QUAC" if mode == "quac" else "直接导出"
            glt = "有官方 GLT" if info["official_glt"] else "无官方 GLT"
            self.summary.set(f"{info['instrument']}　{info['product_level'] or info['level']}　{info['cube']}　"
                             f"{' × '.join(map(str,info['shape']))}（波段、行、列）　{glt}　{operation}")
        except (OSError, ValueError, KeyError) as e:
            self.summary.set(str(e))

    def write(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        src, dst, engine = (v.get().strip() for v in (self.source, self.target, self.engine))
        if not src or not dst or not Path(src).is_file():
            messagebox.showerror("请输入路径", "请选择有效的 NC 文件和输出文件夹。")
            return
        try:
            rate = float(self.minimum_valid.get().strip() or "0")
            if not 0 <= rate <= 100:
                raise ValueError
        except ValueError:
            messagebox.showerror("有效率", "请输入 0–100 之间的百分数，或留空。")
            return
        options = Options(level=LEVELS[self.level.get()], correction=CORRECTION[self.correction.get()],
                          mask_bad_bands=self.mask.get(), report=self.report.get(), engine=Path(engine) if engine else None,
                          grid=GRIDS[self.grid.get()], drop_bad=self.drop_bad.get(), drop_empty=self.drop_empty.get(),
                          remove_bands=self.excluded.get(), min_valid_percent=rate)
        self.cancel = Event()
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        for widget in self.settings:
            widget.configure(state="disabled")
        self.progress.start(12)
        self.write(f"开始 {Path(src).name}")
        job_cancel = self.cancel

        def job():
            try:
                result = convert(Path(src), Path(dst), options, lambda msg: self.queue.put(("log",msg)), job_cancel)
                self.queue.put(("done", str(result)))
            except InterruptedError:
                self.queue.put(("cancelled", "已取消。"))
            except Exception as e:
                self.queue.put(("error", str(e)))

        Thread(target=job, daemon=True).start()

    def stop(self):
        if self.cancel:
            self.cancel.set()
            self.stop_button.configure(state="disabled")
            self.write("正在取消…")

    def close(self):
        if self.cancel:
            if messagebox.askyesno("取消转换？", "关闭窗口会取消当前转换。"):
                self.closing = True
                self.stop()
        else:
            self.window.destroy()

    def poll(self):
        try:
            while True:
                event, content = self.queue.get_nowait()
                self.write(content)
                if event == "log":
                    continue
                self.cancel = None
                if self.closing:
                    self.window.destroy()
                    return
                self.progress.stop()
                for widget in self.settings:
                    widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
                self.run_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if event == "error":
                    messagebox.showerror("转换失败", content)
        except Empty:
            pass
        self.window.after(100, self.poll)


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--level", choices=["auto","radiance","reflectance"], default="auto")
    parser.add_argument("--correction", choices=["auto","none","quac"], default="auto")
    parser.add_argument("--grid", choices=["auto","ort","native"], default="auto")
    parser.add_argument("--no-glt", action="store_true", help="Compatibility alias for --grid native")
    parser.add_argument("--drop-bad", action="store_true")
    parser.add_argument("--drop-empty", action="store_true")
    parser.add_argument("--remove-bands", default="")
    parser.add_argument("--min-valid-percent", type=float, default=0.)
    parser.add_argument("--no-bbl", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--log", type=Path, help="Write diagnostics even when invoked from a windowed build")
    args = parser.parse_args()

    def emit(s):
        if args.log:
            with args.log.open("a",encoding="utf-8") as f:
                f.write(s+"\n")
        if sys.stdout is not None:
            print(s,flush=True)

    try:
        if args.inspect:
            emit(json.dumps(inspect_nc(args.input,args.level),ensure_ascii=False))
        else:
            convert(args.input,args.output or args.input.parent/"ENVI",
                    Options(level=args.level, correction=args.correction, mask_bad_bands=not args.no_bbl,
                            report=args.report, engine=args.engine, grid="native" if args.no_glt else args.grid,
                            drop_bad=args.drop_bad, drop_empty=args.drop_empty, remove_bands=args.remove_bands,
                            min_valid_percent=args.min_valid_percent),emit)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        emit(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--ui-smoke":
        root = tk.Tk()
        root.withdraw()
        app = App(root)
        root.update()
        root.destroy()
        Path(sys.argv[2]).write_text("Tk window and controls created\n", encoding="utf-8")
        raise SystemExit(0)
    if len(sys.argv) > 1:
        raise SystemExit(run_cli())
    root = tk.Tk()
    App(root)
    root.mainloop()


