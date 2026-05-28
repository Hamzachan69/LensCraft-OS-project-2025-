"""
Lens Craft v2.0  –  GUI  (Python / Tkinter)
Authors: Talha Abbas & Hamza Khan

Screens:
  0  Splash      – animated logo + menu buttons
  1  How to Use  – usage guide
  2  About       – project background
  3  Process     – drop-zone + mode selector + run button
  4  Loading     – animated progress bar
  5  Result      – before / after comparison + save / retry
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import tkinter.font as tkfont
import threading
import time
import os
import math
import sys
import logging
import datetime
import random

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageFilter, ImageOps, ImageDraw

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────
LOG_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(LOG_DIR, "lens_craft.log")

logger = logging.getLogger("LensCraft")
logger.setLevel(logging.DEBUG)

# File handler – detailed logs with timestamps
_fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
_fh.setLevel(logging.DEBUG)
_fh.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
))
logger.addHandler(_fh)

# Console handler – info only, with safe encoding for Windows
import io
_safe_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                errors="replace", line_buffering=True)
_ch = logging.StreamHandler(_safe_stdout)
_ch.setLevel(logging.INFO)
_ch.setFormatter(logging.Formatter("[LensCraft] %(message)s"))
logger.addHandler(_ch)

logger.info("=" * 60)
logger.info("  LENS CRAFT v2.0  –  Session started")
logger.info("=" * 60)


class PerfTimer:
    """Context manager for timing blocks and writing to logs."""
    def __init__(self, label: str):
        self.label = label
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        logger.debug(f"⏱  START  │ {self.label}")
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        logger.info(f"⏱  DONE   │ {self.label}  →  {self.elapsed:.4f}s")


# ─────────────────────────────────────────────
#  PALETTE / CONSTANTS
# ─────────────────────────────────────────────
BG_DEEP    = "#0a0014"
BG_PANEL   = "#130025"
PURPLE_DIM = "#2a0055"
PURPLE_MID = "#5533aa"
PURPLE_LT  = "#7755cc"
CYAN       = "#00e5ff"
CYAN_DIM   = "#0099dd"
TEXT_PRI   = "#e0d0ff"
TEXT_SEC   = "#9988cc"
TEXT_MUT   = "#5544aa"
BORDER     = "#3a1a88"

# ─────────────────────────────────────────────
#  SEMAPHORE (mirrors POSIX sem_t from C++)
# ─────────────────────────────────────────────
class Semaphore:
    def __init__(self, initial: int = 0):
        self._sem = threading.Semaphore(initial)

    def wait(self):   self._sem.acquire()
    def post(self):   self._sem.release()


# ─────────────────────────────────────────────
#  IMAGE PROCESSING  (mirrors main.py logic)
# ─────────────────────────────────────────────
def build_fg_mask(src: np.ndarray) -> np.ndarray:
    with PerfTimer("Rembg AI foreground mask"):
        # Import rembg lazily so the app starts up quickly even if it's not installed
        try:
            from rembg import remove
            from PIL import Image
        except ImportError:
            logger.error("rembg is not installed. Please run: pip install rembg")
            messagebox.showerror("Dependency Error", "Please install rembg: pip install rembg")
            return np.zeros(src.shape[:2], dtype=np.uint8)

        # Convert OpenCV BGR to PIL Image (RGB) for rembg
        src_rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(src_rgb)
        
        # The first time this runs, it will download a ~170MB U2Net model automatically
        logger.info("Running U2Net AI segmentation (may download weights on first run)...")
        out_pil = remove(pil_img)
        
        # Convert back to numpy to extract the alpha channel mask
        out_rgba = np.array(out_pil)
        alpha = out_rgba[:, :, 3]
        
        # Threshold alpha to create a crisp 0/255 binary mask
        fg_mask = np.where(alpha > 128, 255, 0).astype(np.uint8)
        
    return fg_mask


def blur_region(src, blurred, fg_mask, dst, start_row, end_row, sem: Semaphore):
    sem.wait()
    for r in range(start_row, end_row):
        for c in range(src.shape[1]):
            dst[r, c] = blurred[r, c] if fg_mask[r, c] == 0 else src[r, c]


def apply_blur_multithreaded(src, blurred, fg_mask):
    with PerfTimer("Multi-threaded blur compositing"):
        num_threads = os.cpu_count() or 4
        logger.debug(f"   Using {num_threads} threads for blur compositing")
        dst = src.copy()
        sem = Semaphore(0)
        rows_per_thread = src.shape[0] // num_threads
        workers = []
        for i in range(num_threads):
            s = i * rows_per_thread
            e = src.shape[0] if i == num_threads - 1 else s + rows_per_thread
            t = threading.Thread(target=blur_region,
                                 args=(src, blurred, fg_mask, dst, s, e, sem))
            workers.append(t)
            t.start()
        for _ in range(num_threads):
            sem.post()
        for t in workers:
            t.join()
    return dst


def apply_grayscale_fg(dst, fg_mask):
    with PerfTimer("Grayscale foreground compositing"):
        gray_bgr = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray_bgr, cv2.COLOR_GRAY2BGR)
        result = gray_bgr.copy()
        fg = fg_mask == 255
        result[fg] = dst[fg]
    return result


def remove_background(src, fg_mask):
    with PerfTimer("Background removal (alpha channel)"):
        bgra = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = fg_mask
    return bgra


def process_image(src_bgr: np.ndarray, mode: str) -> np.ndarray:
    logger.info(f"─── Processing pipeline: mode={mode}, "
                f"size={src_bgr.shape[1]}x{src_bgr.shape[0]} ───")
    with PerfTimer(f"TOTAL pipeline (mode={mode})") as total:
        fg_mask = build_fg_mask(src_bgr)
        if mode == "trans":
            result = remove_background(src_bgr, fg_mask)
        else:
            with PerfTimer("OpenCV box blur (21×21)"):
                blurred = cv2.blur(src_bgr, (21, 21))
            dst = apply_blur_multithreaded(src_bgr, blurred, fg_mask)
            if mode == "gray":
                result = apply_grayscale_fg(dst, fg_mask)
            else:
                result = dst   # blur
    logger.info(f"─── Pipeline complete: {total.elapsed:.4f}s total ───")
    return result


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def cv2_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.shape[2] == 4:
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA))
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def fit_image(img: Image.Image, box_w: int, box_h: int) -> ImageTk.PhotoImage:
    img_copy = img.copy()
    img_copy.thumbnail((box_w, box_h), Image.LANCZOS)
    return ImageTk.PhotoImage(img_copy)


def hex_lerp(c1: str, c2: str, t: float) -> str:
    r1,g1,b1 = int(c1[1:3],16), int(c1[3:5],16), int(c1[5:7],16)
    r2,g2,b2 = int(c2[1:3],16), int(c2[3:5],16), int(c2[5:7],16)
    r = int(r1 + (r2-r1)*t)
    g = int(g1 + (g2-g1)*t)
    b = int(b1 + (b2-b1)*t)
    return f"#{r:02x}{g:02x}{b:02x}"


def create_lens_icon(size=64):
    """Programmatically create a camera-lens icon for the taskbar."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    r = size // 2 - 2

    # Outer ring – purple
    draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                 fill=(42, 0, 85, 255), outline=(0, 229, 255, 255), width=2)
    # Mid ring – darker
    r2 = int(r * 0.70)
    draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2],
                 fill=(19, 0, 37, 255), outline=(85, 51, 170, 255), width=2)
    # Inner glass – cyan glow
    r3 = int(r * 0.40)
    draw.ellipse([cx - r3, cy - r3, cx + r3, cy + r3],
                 fill=(0, 153, 221, 200), outline=(0, 229, 255, 255), width=2)
    # Centre dot
    r4 = int(r * 0.12)
    draw.ellipse([cx - r4, cy - r4, cx + r4, cy + r4],
                 fill=(0, 229, 255, 255))
    return img


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────
class LensCraftApp(tk.Tk):
    def __init__(self):
        super().__init__()

        # ── Screen-aware sizing ──
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        logger.info(f"Screen resolution: {screen_w}x{screen_h}")

        # Scale window to ~75% of screen, capped at reasonable bounds
        self.WIN_W = max(900, min(int(screen_w * 0.75), 1600))
        self.WIN_H = max(620, min(int(screen_h * 0.75), 1000))

        # Centre on screen
        pos_x = (screen_w - self.WIN_W) // 2
        pos_y = (screen_h - self.WIN_H) // 2

        # 📷 in title
        self.title("📷 Lens Craft v2.0")
        self.geometry(f"{self.WIN_W}x{self.WIN_H}+{pos_x}+{pos_y}")
        self.resizable(True, True)
        self.minsize(900, 620)
        self.configure(bg=BG_DEEP)

        logger.info(f"Window size: {self.WIN_W}x{self.WIN_H}  at ({pos_x},{pos_y})")

        # ── Taskbar icon ──
        self._set_icon()

        # ── Pixel fonts ──
        self._init_fonts()

        # state
        self.current_mode  = tk.StringVar(value="blur")
        self.src_path      = None
        self.src_bgr       = None
        self.src_pil       = None
        self.result_arr    = None
        self.result_pil    = None

        # ── Animated grid background ──
        self.bg_canvas = tk.Canvas(self, bg=BG_DEEP, highlightthickness=0)
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self._grid_offset_x = 0.0
        self._grid_offset_y = 0.0
        self._grid_vx = 0.3   # pixels per frame drift in X
        self._grid_vy = 0.15  # pixels per frame drift in Y
        self._draw_bg()
        self._animate_grid()

        # frames – all stacked at same position
        self.frames = {}
        for name in ("splash","howto","about","process","loading","result"):
            f = tk.Frame(self, bg=BG_DEEP)
            f.place(x=0, y=0, relwidth=1, relheight=1)
            f.place_forget()
            self.frames[name] = f

        self._build_splash()
        self._build_howto()
        self._build_about()
        self._build_process()
        self._build_loading()
        self._build_result()

        self._show("splash")
        self._animate_splash()

        # Handle resize
        self.bind("<Configure>", self._on_resize)

        logger.info("App initialised – showing splash screen")

    # ── ICON ─────────────────────────────────────
    def _set_icon(self):
        """Set taskbar/title bar icon to a camera lens."""
        try:
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "lens_icon.png")
            if os.path.exists(icon_path):
                icon_img = Image.open(icon_path)
                icon_img = icon_img.resize((64, 64), Image.LANCZOS)
            else:
                icon_img = create_lens_icon(64)

            self._icon_photo = ImageTk.PhotoImage(icon_img)
            self.iconphoto(True, self._icon_photo)
            logger.info("Taskbar icon set successfully")
        except Exception as e:
            logger.warning(f"Could not set icon: {e}")

    # ── FONTS ────────────────────────────────────
    def _init_fonts(self):
        """Register pixel-style fonts. Try system pixel fonts, fall back to Courier."""
        pixel_families = [
            "Press Start 2P",
            "PressStart2P",
            "Silkscreen",
            "VT323",
            "Terminus",
            "Fixedsys",
            "Terminal",
            "Courier New",
            "Courier",
        ]

        available = set(tkfont.families())
        chosen = "Courier"
        for fam in pixel_families:
            if fam in available:
                chosen = fam
                break

        logger.info(f"Font family chosen: '{chosen}'")

        scale = self.WIN_W / 900.0

        self.FONT_PIXEL    = (chosen, max(9, int(10 * scale)), "bold")
        self.FONT_MONO     = (chosen, max(9, int(10 * scale)))
        self.FONT_MONO_SM  = (chosen, max(8, int(9 * scale)))
        self.FONT_MONO_LG  = (chosen, max(11, int(12 * scale)), "bold")
        self.FONT_TITLE    = (chosen, max(16, int(18 * scale)), "bold")
        self.FONT_HEADING  = (chosen, max(12, int(13 * scale)), "bold")
        self.FONT_SUBTITLE = (chosen, max(7, int(8 * scale)))
        self.FONT_HUGE     = (chosen, max(22, int(28 * scale)), "bold")
        self.FONT_ICON     = (chosen, max(24, int(28 * scale)), "bold")
        self.FONT_BTN      = (chosen, max(9, int(10 * scale)), "bold")
        self.FONT_DROP_PLUS = (chosen, max(32, int(40 * scale)), "bold")
        self.FONT_DROP_TXT = (chosen, max(9, int(10 * scale)))
        self.FONT_SPINNER  = (chosen, max(14, int(18 * scale)))
        self.FONT_INFO_TITLE = (chosen, max(18, int(22 * scale)), "bold")
        self.FONT_INFO_BODY = (chosen, max(9, int(10 * scale)))
        self.FONT_EMOJI_LG = ("Segoe UI Emoji", max(26, int(32 * scale)))

    # ── RESIZE HANDLER ───────────────────────────
    def _on_resize(self, event):
        if event.widget is self:
            new_w = event.width
            new_h = event.height
            if abs(new_w - self.WIN_W) > 10 or abs(new_h - self.WIN_H) > 10:
                self.WIN_W = new_w
                self.WIN_H = new_h

    # ── ANIMATED GRID BACKGROUND ─────────────────
    def _draw_bg(self):
        c = self.bg_canvas
        c.delete("grid")
        c.delete("scanline")
        w = self.winfo_width() or self.WIN_W
        h = self.winfo_height() or self.WIN_H
        step = 32
        ox = self._grid_offset_x % step
        oy = self._grid_offset_y % step

        # Grid lines with offset for animation
        for x_i in range(-1, w // step + 2):
            x = x_i * step + ox
            c.create_line(x, 0, x, h, fill="#1a0035", width=1, tags="grid")
        for y_i in range(-1, h // step + 2):
            y = y_i * step + oy
            c.create_line(0, y, w, y, fill="#1a0035", width=1, tags="grid")

        # Scanlines (static, drawn once or refreshed)
        for y in range(0, h, 4):
            c.create_line(0, y, w, y, fill="#050010", width=1,
                          stipple="gray25" if y % 8 == 0 else "gray12",
                          tags="scanline")

    def _animate_grid(self):
        """Slowly drift the grid background."""
        self._grid_offset_x += self._grid_vx
        self._grid_offset_y += self._grid_vy

        # Redraw only grid lines, not scanlines (performance)
        c = self.bg_canvas
        c.delete("grid")
        w = self.winfo_width() or self.WIN_W
        h = self.winfo_height() or self.WIN_H
        step = 32
        ox = self._grid_offset_x % step
        oy = self._grid_offset_y % step

        for x_i in range(-1, w // step + 2):
            x = x_i * step + ox
            c.create_line(x, 0, x, h, fill="#1a0035", width=1, tags="grid")
        for y_i in range(-1, h // step + 2):
            y = y_i * step + oy
            c.create_line(0, y, w, y, fill="#1a0035", width=1, tags="grid")

        # Keep grid below scanlines
        c.tag_lower("grid")

        self.after(50, self._animate_grid)

    # ── NAVIGATION ──────────────────────────────
    def _show(self, name: str):
        for k, f in self.frames.items():
            f.place_forget()
        f = self.frames[name]
        f.place(x=0, y=0, relwidth=1, relheight=1)
        f.tkraise()
        logger.debug(f"Screen → {name}")

    # ── SPLASH ──────────────────────────────────
    def _build_splash(self):
        f = self.frames["splash"]
        f.configure(bg=BG_DEEP)

        # Camera emoji top-left
        cam_lbl = tk.Label(f, text="📷", font=("Segoe UI Emoji", 16),
                           bg=BG_DEEP)
        cam_lbl.place(x=12, y=8)

        logo_frame = tk.Frame(f, bg=PURPLE_DIM, bd=0,
                              highlightthickness=2,
                              highlightbackground=PURPLE_MID)
        logo_frame.place(relx=0.5, rely=0.33, anchor="center")

        icon_lbl = tk.Label(logo_frame, text="📷",
                            font=("Segoe UI Emoji", max(36, int(44 * self.WIN_W / 900))),
                            bg=PURPLE_DIM, pady=4)
        icon_lbl.pack(padx=40, pady=(18,4))

        title_lbl = tk.Label(logo_frame, text="LENS CRAFT",
                             font=(self.FONT_TITLE[0], max(18, int(22 * self.WIN_W / 900)), "bold"),
                             fg=CYAN, bg=PURPLE_DIM)
        title_lbl.pack()

        sub_lbl = tk.Label(logo_frame, text="AN OPERATING SYSTEM'S PROJECT",
                           font=self.FONT_SUBTITLE, fg=TEXT_SEC, bg=PURPLE_DIM)
        sub_lbl.pack(pady=(2,16))

        self._splash_logo = logo_frame

        btn_data = [
            ("▶  START",       lambda: self._show("process")),
            ("?  HOW TO USE",  lambda: self._show("howto")),
            ("ℹ  ABOUT",       lambda: self._show("about")),
        ]
        self._splash_btns = []
        btn_container = tk.Frame(f, bg=BG_DEEP)
        btn_container.place(relx=0.5, rely=0.72, anchor="center")

        for txt, cmd in btn_data:
            btn = self._pixel_btn(btn_container, txt, cmd, width=22)
            btn.pack(pady=5)
            self._splash_btns.append(btn)

        tk.Label(f, text="VERSION 2.0", font=self.FONT_SUBTITLE,
                 fg=TEXT_MUT, bg=BG_DEEP).place(relx=0.02, rely=0.96, anchor="sw")

    def _animate_splash(self):
        logo = self._splash_logo
        logo.place_forget()

        steps = 30
        def fade(i=0):
            if i > steps:
                self._stagger_buttons()
                return
            t = i / steps
            logo.place(relx=0.5, rely=0.33, anchor="center")
            logo.configure(highlightbackground=hex_lerp(BG_DEEP, PURPLE_MID, t))
            for child in logo.winfo_children():
                try:
                    orig_fg = child.cget("fg")
                    child.configure(fg=hex_lerp(BG_DEEP, orig_fg, t))
                except:
                    pass
            self.after(20, lambda: fade(i+1))
        fade()

    def _stagger_buttons(self):
        for i, btn in enumerate(self._splash_btns):
            btn.configure(fg=BG_DEEP)
            def show_btn(b=btn, delay_i=i):
                def do():
                    b.configure(fg=TEXT_SEC)
                self.after(delay_i * 180, do)
            show_btn()

    # ── INFO SCREENS (How To / About) ────────────
    def _build_info_screen(self, key, title, lines):
        """Build a centralized info screen with camera + title header."""
        f = self.frames[key]
        f.configure(bg=BG_DEEP)

        # ── Centered header: camera emoji + title ──
        header_frame = tk.Frame(f, bg=BG_DEEP)
        header_frame.place(relx=0.5, rely=0.08, anchor="center")

        tk.Label(header_frame, text="📷", font=self.FONT_EMOJI_LG,
                 bg=BG_DEEP).pack()
        tk.Label(header_frame, text=title, font=self.FONT_INFO_TITLE,
                 fg=CYAN, bg=BG_DEEP).pack(pady=(4, 0))

        # ── Separator ──
        sep = tk.Frame(f, bg=BORDER, height=2)
        sep.place(relx=0.5, rely=0.16, anchor="center", relwidth=0.7)

        # ── Centered content area ──
        content_frame = tk.Frame(f, bg=BG_DEEP)
        content_frame.place(relx=0.5, rely=0.55, anchor="center",
                           relwidth=0.75, relheight=0.62)

        for line in lines:
            color  = line.get("color", TEXT_PRI)
            fnt    = line.get("font",  self.FONT_INFO_BODY)
            indent = line.get("indent", 0)
            txt    = line.get("text", "")
            gap    = line.get("gap", 26)
            center = line.get("center", False)

            anchor = "center" if center else "w"
            justify = "center" if center else "left"

            lbl = tk.Label(content_frame, text=txt, font=fnt, fg=color,
                           bg=BG_DEEP, anchor=anchor, justify=justify,
                           wraplength=750)
            lbl.pack(anchor=anchor, padx=(indent, 0), pady=(0, max(0, gap - 18)))

        # ── Back button centered at bottom ──
        self._pixel_btn(f, "←  BACK", lambda: self._show("splash"),
                        width=14).place(relx=0.5, rely=0.93, anchor="center")

    def _build_howto(self):
        self._build_info_screen("howto", "HOW TO USE", [
            {"text":"1.  Press  ▶ START  on the main menu.",
             "color":TEXT_PRI},
            {"text":"2.  Click the image canvas to select your image.",
             "color":TEXT_PRI, "gap":28},
            {"text":"3.  Select a processing mode:",
             "color":TEXT_PRI},
            {"text":"BLUR  – Blurs the background, keeps the foreground sharp.",
             "color":CYAN, "indent":28, "gap":22},
            {"text":"GRAY  – Converts background to greyscale; foreground stays coloured.",
             "color":CYAN, "indent":28, "gap":22},
            {"text":"TRANS – Removes the background entirely (transparent PNG).",
             "color":CYAN, "indent":28, "gap":28},
            {"text":"4.  Press  PROCESS IMAGE  to run GrabCut segmentation.",
             "color":TEXT_PRI},
            {"text":"5.  View the before / after comparison, then save or retry.",
             "color":TEXT_PRI, "gap":32},
            {"text":"── ESTIMATED PROCESSING TIMES ──",
             "color":CYAN, "gap":24, "center": True,
             "font": self.FONT_MONO_SM},
            {"text":"Small   (720p  ~1 MP)   ≈  5–15 sec  │  Fast, ideal for quick edits",
             "color":TEXT_PRI, "font": self.FONT_MONO_SM, "gap":22},
            {"text":"Medium  (1080p ~2 MP)   ≈ 15–40 sec  │  Standard processing time",
             "color":TEXT_PRI, "font": self.FONT_MONO_SM, "gap":22},
            {"text":"Large   (1440p ~4 MP)   ≈ 40–90 sec  │  Noticeable wait (semaphore row-by-row)",
             "color":TEXT_PRI, "font": self.FONT_MONO_SM, "gap":22},
            {"text":"XL/2K+  (2160p ~8 MP)   ≈ 2–5+ min   │  Slow – semaphore processes each pixel sequentially",
             "color":TEXT_PRI, "font": self.FONT_MONO_SM, "gap":28},
            {"text":"* The semaphore-based compositing iterates every pixel row-by-row per thread.",
             "color":TEXT_MUT, "font": self.FONT_MONO_SM, "gap":20},
            {"text":"* Larger images = more pixels = longer waits. Resize before processing for speed.",
             "color":TEXT_MUT, "font": self.FONT_MONO_SM, "gap":20},
            {"text":"* TRANS mode skips the slow compositing step and is faster for all sizes.",
             "color":TEXT_MUT, "font": self.FONT_MONO_SM},
        ])

    def _build_about(self):
        self._build_info_screen("about", "ABOUT", [
            {"text":"LENS CRAFT v2.0",
             "color":CYAN, "font":self.FONT_MONO_LG, "gap":30, "center": True},
            {"text":"Lens Craft is a collaborative project developed by Talha Abbas and Hamza Khan.",
             "color":TEXT_PRI, "gap":28, "center": True},
            {"text":(
                "It originated as an Operating System project implemented in C++, where we focused on "
                "high-performance concurrency by manually managing threads with custom semaphores."
            ), "color":TEXT_PRI, "gap":30, "center": True},
            {"text":(
                "Hamza subsequently ported the software to Python to create a fully functional GUI, "
                "preserving the original multi-threaded logic to ensure efficient, real-time image processing."
            ), "color":TEXT_PRI, "gap":32, "center": True},
            {"text":"* Segmentation: OpenCV GrabCut algorithm.",
             "color":TEXT_MUT, "font": self.FONT_MONO_SM, "gap":20, "center": True},
            {"text":"* Concurrency: threading.Semaphore mirrors POSIX sem_t from the C++ original.",
             "color":TEXT_MUT, "font": self.FONT_MONO_SM, "center": True},
        ])

    # ── PROCESS SCREEN ───────────────────────────
    def _build_process(self):
        f = self.frames["process"]
        f.configure(bg=BG_DEEP)

        # Camera emoji top-left
        tk.Label(f, text="📷", font=("Segoe UI Emoji", 16),
                 bg=BG_DEEP).place(x=12, y=8)

        # Title – centered
        tk.Label(f, text="ADD YOUR IMAGE", font=self.FONT_HEADING,
                 fg=CYAN, bg=BG_DEEP).place(relx=0.5, y=28, anchor="n")

        # Drop canvas frame – centered
        self.drop_frame = tk.Frame(f, bg="#080012", highlightthickness=2,
                                   highlightbackground=PURPLE_MID)
        self.drop_frame.place(relx=0.5, y=62, anchor="n",
                             relwidth=0.89, relheight=0.48)

        self.drop_canvas = tk.Canvas(self.drop_frame, bg="#080012",
                                     highlightthickness=0, cursor="hand2")
        self.drop_canvas.pack(fill="both", expand=True)

        # Defer the dropzone hint drawing until the canvas is actually visible
        def _on_drop_canvas_map(event):
            self._draw_dropzone()
        self.drop_canvas.bind("<Map>", _on_drop_canvas_map)

        self.drop_canvas.bind("<Button-1>", self._pick_file)
        self.drop_canvas.bind("<Enter>",
            lambda e: self.drop_frame.configure(highlightbackground=CYAN))
        self.drop_canvas.bind("<Leave>",
            lambda e: self.drop_frame.configure(
                highlightbackground=PURPLE_MID if not self.src_path else CYAN_DIM))

        # Mode selector – CENTERED
        mode_frame = tk.Frame(f, bg=BG_DEEP)
        mode_frame.place(relx=0.5, rely=0.63, anchor="n")

        tk.Label(mode_frame, text="SELECT MODE:", font=self.FONT_MONO_SM,
                 fg=TEXT_SEC, bg=BG_DEEP).pack(anchor="center")

        btn_row = tk.Frame(mode_frame, bg=BG_DEEP)
        btn_row.pack(anchor="center", pady=(6, 0))

        self._mode_btns = {}
        modes = [("BLUR","blur"), ("GRAY","gray"), ("TRANS","trans")]
        for i, (label, val) in enumerate(modes):
            btn = self._mode_toggle(btn_row, label, val)
            btn.pack(side="left", padx=(0, 12))
            self._mode_btns[val] = btn
        self._refresh_mode_btns()

        # Process button – centered
        self.run_btn = tk.Button(
            f, text="▶  PROCESS IMAGE",
            font=self.FONT_MONO_LG, fg=CYAN, bg=PURPLE_DIM,
            activeforeground=BG_DEEP, activebackground=CYAN,
            highlightthickness=2, highlightbackground=CYAN_DIM,
            bd=0, padx=0, pady=10, cursor="hand2", state="disabled",
            command=self._start_processing
        )
        self.run_btn.place(relx=0.5, rely=0.76, anchor="n",
                          relwidth=0.89, height=48)

        # Back button – centered
        self._pixel_btn(f, "←  BACK", lambda: self._show("splash"),
                        width=14).place(relx=0.5, rely=0.90, anchor="n")

    def _draw_dropzone(self, has_image=False):
        """Draw the + and hint text perfectly centered in the drop canvas."""
        c = self.drop_canvas
        c.delete("hint")
        if not has_image:
            # Force geometry update so we get real sizes
            c.update_idletasks()
            cw = c.winfo_width()
            ch = c.winfo_height()
            # Fallback if still not rendered
            if cw < 10:
                cw = self.WIN_W - 96
            if ch < 10:
                ch = 300
            cx, cy = cw // 2, ch // 2
            c.create_text(cx, cy - 20, text="+", font=self.FONT_DROP_PLUS,
                          fill=PURPLE_MID, tags="hint")
            c.create_text(cx, cy + 36, text="CLICK OR DROP IMAGE HERE",
                          font=self.FONT_DROP_TXT, fill=PURPLE_MID, tags="hint")

    def _pick_file(self, _event=None):
        path = filedialog.askopenfilename(
            filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                       ("All","*.*")])
        if path:
            logger.info(f"File selected: {path}")
            with PerfTimer("Image load (cv2.imread + PIL convert)"):
                self._load_image(path)

    def _load_image(self, path: str):
        self.src_path = path
        self.src_bgr  = cv2.imread(path)
        if self.src_bgr is None:
            logger.error(f"Failed to open image: {path}")
            messagebox.showerror("Error", f"Cannot open image:\n{path}")
            return
        h, w = self.src_bgr.shape[:2]
        logger.info(f"Image loaded: {w}x{h}, {os.path.getsize(path)/1024:.1f} KB")
        self.src_pil = cv2_to_pil(self.src_bgr)
        c = self.drop_canvas
        c.delete("all")
        c.update_idletasks()
        cw = c.winfo_width()
        ch = c.winfo_height()
        if cw < 10:
            cw = self.WIN_W - 96
        if ch < 10:
            ch = 300
        thumb = fit_image(self.src_pil, cw, ch)
        c._thumb = thumb
        c.create_image(cw // 2, ch // 2, image=thumb)
        self.drop_frame.configure(highlightbackground=CYAN_DIM)
        self.run_btn.configure(state="normal")

    def _mode_toggle(self, parent, label: str, val: str):
        def cmd():
            self.current_mode.set(val)
            self._refresh_mode_btns()
            logger.debug(f"Mode changed to: {val}")
        return tk.Button(parent, text=label, font=self.FONT_BTN,
                         fg=TEXT_SEC, bg=BG_PANEL,
                         activeforeground=CYAN, activebackground=PURPLE_DIM,
                         highlightthickness=1, highlightbackground=PURPLE_MID,
                         bd=0, width=14, pady=7, cursor="hand2", command=cmd)

    def _refresh_mode_btns(self):
        active = self.current_mode.get()
        for val, btn in self._mode_btns.items():
            if val == active:
                btn.configure(fg=CYAN, bg=PURPLE_DIM,
                              highlightbackground=CYAN)
            else:
                btn.configure(fg=TEXT_SEC, bg=BG_PANEL,
                              highlightbackground=PURPLE_MID)

    # ── LOADING SCREEN ───────────────────────────
    def _build_loading(self):
        f = self.frames["loading"]
        f.configure(bg=BG_DEEP)

        # Pixelated circle spinner canvas
        spinner_size = 160
        self._spinner_canvas = tk.Canvas(f, width=spinner_size, height=spinner_size,
                                         bg=BG_DEEP, highlightthickness=0)
        self._spinner_canvas.place(relx=0.5, rely=0.38, anchor="center")
        self._spinner_size = spinner_size
        self._spinner_segments = 12
        self._spinner_phase = 0
        self._spinner_block_size = 14  # pixel block size

        # Status message below the spinner
        self._load_msg_var = tk.StringVar(value="PROCESSING...")
        tk.Label(f, textvariable=self._load_msg_var,
                 font=self.FONT_MONO_LG, fg=CYAN, bg=BG_DEEP
                 ).place(relx=0.5, rely=0.58, anchor="center")

    def _draw_pixel_spinner(self):
        """Draw a pixelated circle spinner – blocks arranged in a ring."""
        c = self._spinner_canvas
        c.delete("spinner")
        cx = self._spinner_size // 2
        cy = self._spinner_size // 2
        radius = (self._spinner_size // 2) - 20
        n = self._spinner_segments
        bs = self._spinner_block_size  # block size

        for i in range(n):
            angle = (2 * math.pi * i / n) - (math.pi / 2)  # start from top
            bx = cx + radius * math.cos(angle)
            by = cy + radius * math.sin(angle)

            # Determine color: highlighted segment + trail
            dist = (i - self._spinner_phase) % n
            if dist == 0:
                color = CYAN
            elif dist == 1:
                color = CYAN_DIM
            elif dist == 2:
                color = PURPLE_LT
            elif dist == 3:
                color = PURPLE_MID
            else:
                color = PURPLE_DIM

            # Draw a pixel block (square)
            x1 = bx - bs // 2
            y1 = by - bs // 2
            x2 = bx + bs // 2
            y2 = by + bs // 2
            c.create_rectangle(x1, y1, x2, y2, fill=color,
                             outline="", tags="spinner")

    def _start_processing(self):
        self._show("loading")
        self._is_loading = True
        self._load_progress = 0
        self._spinner_phase = 0
        msgs = ["RUNNING U2NET AI...", "SEGMENTING FOREGROUND...",
                "SPAWNING THREADS...", "COMPOSITING REGIONS...",
                "FINALISING OUTPUT..."]
        self._load_msg_idx = 0
        self._load_msgs = msgs
        self._animate_loading()

        mode = self.current_mode.get()
        src  = self.src_bgr.copy()

        logger.info(f"▶ Processing started: mode={mode}")
        self._proc_start_time = time.perf_counter()

        def worker():
            result = process_image(src, mode)
            self.after(0, lambda: self._finish_processing(result))

        threading.Thread(target=worker, daemon=True).start()

    def _animate_loading(self):
        if getattr(self, "_is_loading", False) is False:
            return
        
        self._load_progress = min(self._load_progress + 1.2, 92)

        # Rotate the spinner
        self._spinner_phase = (self._spinner_phase + 1) % self._spinner_segments
        self._draw_pixel_spinner()

        # Update status message
        idx = min(int(self._load_progress / 20), len(self._load_msgs)-1)
        self._load_msg_var.set(self._load_msgs[idx])

        self.after(100, self._animate_loading)

    def _finish_processing(self, result_arr: np.ndarray):
        self._is_loading = False
        elapsed = time.perf_counter() - self._proc_start_time
        logger.info(f"✔ Processing complete: wall-clock {elapsed:.4f}s")

        time.sleep(0.1)
        self.result_arr = result_arr
        self.result_pil = cv2_to_pil(result_arr)
        self.after(300, self._show_result)

    # ── RESULT SCREEN ────────────────────────────
    def _build_result(self):
        f = self.frames["result"]
        f.configure(bg=BG_DEEP)

        # Camera emoji top-left
        tk.Label(f, text="📷", font=("Segoe UI Emoji", 16),
                 bg=BG_DEEP).place(x=12, y=8)

        # Header – centered
        tk.Label(f, text="RESULT", font=self.FONT_HEADING,
                 fg=CYAN, bg=BG_DEEP).place(relx=0.5, y=20, anchor="n")

        self._mode_badge_var = tk.StringVar(value="MODE: BLUR")
        tk.Label(f, textvariable=self._mode_badge_var,
                 font=self.FONT_SUBTITLE, fg=TEXT_MUT, bg=BG_DEEP
                 ).place(relx=0.5, y=48, anchor="n")

        tk.Frame(f, bg=BORDER, height=1).place(relx=0.5, y=64,
                                                anchor="n", relwidth=0.89)

        # Before / After panels using relative layout
        panel_frame = tk.Frame(f, bg=BG_DEEP)
        panel_frame.place(relx=0.5, y=76, anchor="n",
                         relwidth=0.89, relheight=0.62)

        # Before column
        before_col = tk.Frame(panel_frame, bg=BG_DEEP)
        before_col.place(relx=0, rely=0, relwidth=0.48, relheight=1)

        tk.Label(before_col, text="BEFORE", font=self.FONT_MONO_SM,
                 fg=PURPLE_LT, bg=BG_DEEP).pack(anchor="center")
        self.before_canvas = tk.Canvas(before_col, bg="#080012",
                                       highlightthickness=1,
                                       highlightbackground=BORDER)
        self.before_canvas.pack(fill="both", expand=True)

        # After column
        after_col = tk.Frame(panel_frame, bg=BG_DEEP)
        after_col.place(relx=0.52, rely=0, relwidth=0.48, relheight=1)

        tk.Label(after_col, text="AFTER", font=self.FONT_MONO_SM,
                 fg=CYAN, bg=BG_DEEP).pack(anchor="center")
        self.after_canvas = tk.Canvas(after_col, bg="#080012",
                                      highlightthickness=1,
                                      highlightbackground=CYAN_DIM)
        self.after_canvas.pack(fill="both", expand=True)

        # Bottom buttons – centered
        btn_frame = tk.Frame(f, bg=BG_DEEP)
        btn_frame.place(relx=0.5, rely=0.88, anchor="n")

        self._pixel_btn(btn_frame, "↺  RETRY", self._retry, width=20
                        ).pack(side="left", padx=(0, 20))
        self._pixel_btn(btn_frame, "⬇  SAVE OUTPUT", self._save_result, width=20
                        ).pack(side="left", padx=(20, 0))

    def _show_result(self):
        self._show("result")
        mode_labels = {"blur":"MODE: BLUR BG",
                       "gray":"MODE: GREYSCALE BG",
                       "trans":"MODE: TRANSPARENT BG"}
        self._mode_badge_var.set(mode_labels.get(self.current_mode.get(), ""))

        # Use after() to let canvas geometry settle before drawing images
        self.after(50, self._render_result_images)

    def _render_result_images(self):
        """Render before/after images centered in their canvases."""
        self.update_idletasks()

        pw = self.before_canvas.winfo_width()
        ph = self.before_canvas.winfo_height()

        if pw < 10:
            pw = (self.WIN_W - 96 - 16) // 2
        if ph < 10:
            ph = 360

        # Before image – centered
        b_thumb = fit_image(self.src_pil, pw, ph)
        self.before_canvas._img = b_thumb
        self.before_canvas.delete("all")
        self.before_canvas.create_image(pw // 2, ph // 2, image=b_thumb,
                                        anchor="center")

        # After image – centered
        a_thumb = fit_image(self.result_pil, pw, ph)
        self.after_canvas._img = a_thumb
        self.after_canvas.delete("all")
        self.after_canvas.create_image(pw // 2, ph // 2, image=a_thumb,
                                       anchor="center")

        logger.info(f"Result images rendered: canvas={pw}x{ph}")

    def _retry(self):
        logger.info("User pressed RETRY – resetting")
        self.src_path = None
        self.src_bgr  = None
        self.src_pil  = None
        self.result_arr = None
        self.result_pil = None
        c = self.drop_canvas
        c.delete("all")
        self._draw_dropzone()
        self.drop_frame.configure(highlightbackground=PURPLE_MID)
        self.run_btn.configure(state="disabled")
        self._show("process")

    def _save_result(self):
        if self.result_arr is None:
            return
        mode = self.current_mode.get()
        ext  = ".png" if mode == "trans" else ".jpg"
        path = filedialog.asksaveasfilename(
            defaultextension=ext,
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("All","*.*")],
            initialfile=f"lenscaft_output{ext}")
        if not path:
            return
        with PerfTimer(f"Save output → {path}"):
            cv2.imwrite(path, self.result_arr)
        logger.info(f"Output saved: {path}")
        messagebox.showinfo("Saved", f"Output saved to:\n{path}")

    # ── SHARED WIDGET HELPERS ────────────────────
    def _pixel_btn(self, parent, text: str, cmd,
                   width: int = 18) -> tk.Button:
        btn = tk.Button(
            parent, text=text,
            font=self.FONT_BTN, fg=TEXT_SEC, bg=BG_PANEL,
            activeforeground=CYAN, activebackground=PURPLE_DIM,
            highlightthickness=1, highlightbackground=PURPLE_MID,
            bd=0, width=width, pady=8, cursor="hand2", command=cmd
        )
        btn.bind("<Enter>", lambda e: btn.configure(
            fg=CYAN, highlightbackground=CYAN))
        btn.bind("<Leave>", lambda e: btn.configure(
            fg=TEXT_SEC, highlightbackground=PURPLE_MID))
        return btn


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Launching application...")
    with PerfTimer("App startup (init + mainloop enter)"):
        app = LensCraftApp()
    app.mainloop()
    logger.info("Application closed.")