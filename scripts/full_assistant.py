import argparse
import asyncio
import ctypes
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from CTkMessagebox import CTkMessagebox

import customtkinter as ctk
import sounddevice as sd
import websockets
from openai import OpenAI

from doubao_asr_client import (
    BASE_DIR,
    DoubaoASRClient,
    TextDeltaTracker,
    extract_latest_utterance,
    extract_text,
    load_config,
)
from interview_review import generate_review
from rag_engine import RAGEngine, build_resume_overview
from transcript_utils import (
    clean_asr_text,
    is_noise_text,
    join_chinese_fragments,
    read_clean_latest_session,
    read_clean_transcript,
)
from voice_pipeline import QuestionFragmentBuffer, QuestionTurnQueue, normalize_question_key

LOG_DIR = BASE_DIR / "logs"
FULL_PID = LOG_DIR / "full_assistant.pid"
TRANSCRIBE_PID = LOG_DIR / "realtime_transcribe.pid"
HINT_LOG = LOG_DIR / "hint_events.log"

def write_file_async(path: Path, content: str, mode: str = "a"):
    def run():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open(mode, encoding="utf-8") as f:
                f.write(content)
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()

class PerfLogger:
    def __init__(self):
        self.marks = {}
        self.base_time = None
        
    def start_session(self):
        self.marks = {}
        self.base_time = time.perf_counter()
        self.mark("session_start", "收到语音成句转录，开启新交互处理")
        
    def mark(self, tag: str, description: str = ""):
        now = time.perf_counter()
        if self.base_time is None:
            self.base_time = now
        elapsed_ms = (now - self.base_time) * 1000
        self.marks[tag] = (elapsed_ms, description)
        
        log_line = f"[InterviewPerf] {elapsed_ms:5.1f}ms | {tag:<25} | {description}"
        print(log_line)
        write_file_async(LOG_DIR / "performance_perf.log", log_line + "\n")

perf_logger = PerfLogger()

def extract_backend_profile(text: str) -> str:
    """Build a compact, balanced fallback without preferring one employer."""
    return build_resume_overview(text)

FONT_FAMILY = "Microsoft YaHei UI"
COLORS = {
    "window": ("#f8fafc", "#050816"),
    "shell": ("#ffffff", "#07111f"),
    "panel": ("#ffffff", "#0d1b2d"),
    "panel_soft": ("#f8fafc", "#101f33"),
    "panel_deep": ("#e2e8f0", "#0a1424"),
    "border": ("#cbd5e1", "#27415f"),
    "border_soft": ("#cbd5e1", "#1d314b"),
    "text": ("#0f172a", "#f8fafc"),
    "muted": ("#334155", "#93a4b8"),
    "subtle": ("#475569", "#64748b"),
    "cyan": ("#0891b2", "#22d3ee"),
    "blue": ("#2563eb", "#3b82f6"),
    "blue_hover": ("#1d4ed8", "#2563eb"),
    "green": ("#0f766e", "#22c55e"),
    "red": ("#b91c1c", "#ef7777"),
    "button": ("#f1f5f9", "#14243a"),
    "button_hover": ("#e2e8f0", "#1b3455"),
    "card": ("#f8fafc", "#0f2036"),
}


def is_process_running(pid: int) -> bool:
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def pid_from_file(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except ValueError:
        return None
    return pid if is_process_running(pid) else None


def stop_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
    else:
        os.kill(pid, 15)


def normalize_device(device: str | None):
    if device is None or str(device).strip() == "":
        return None
    value = str(device).strip()
    return int(value) if value.isdigit() else value



def list_input_devices() -> list[tuple[str, str]]:
    try:
        import sounddevice as sd
    except Exception:
        return []
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if int(device.get("max_input_channels", 0)) > 0:
            name = str(device.get("name", "Unknown"))
            hostapi = sd.query_hostapis(device.get("hostapi", 0)).get("name", "")
            
            label = f"{index} - {name} ({hostapi})"
            # 智能给系统内录设备打上标识
            if "立体声混音" in name or "Stereo Mix" in name or "Stereo input" in name or "立体声" in name:
                label += " [系统声音内录 · 推荐选此项以屏蔽自己]"
            elif "ToDesk" in name or "Virtual" in name or "虚拟" in name:
                label += " [虚拟声卡内录]"
            elif "麦克风" in name or "Microphone" in name or "Mic" in name:
                label += " [仅录面试者自己/扬声器外放]"
                
            devices.append((str(index), label))
    return devices


class ChatMessageBubble(ctk.CTkFrame):
    def __init__(self, master, sender: str, time_str: str, text: str, is_partial: bool = False, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.sender = sender
        self.is_partial = is_partial
        
        self.grid_columnconfigure(0, weight=1)
        
        # 头部：头像胶囊 + 时间戳
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.pack(anchor="w", padx=10, pady=(5, 2))
        
        # 头像胶囊
        if sender == "面试官":
            avatar_fg = COLORS["blue"][0]
            avatar_text = "面试官"
        elif sender == "候选人":
            avatar_fg = COLORS["green"][0]
            avatar_text = "候选人"
        else:
            avatar_fg = COLORS["subtle"][0]
            avatar_text = sender
            
        self.avatar = ctk.CTkLabel(
            self.header_frame,
            text=avatar_text,
            text_color="#ffffff",
            fg_color=avatar_fg,
            corner_radius=10,
            width=55,
            height=20,
            font=(FONT_FAMILY, 10, "bold")
        )
        self.avatar.pack(side="left")
        
        # 时间戳
        self.time_label = ctk.CTkLabel(
            self.header_frame,
            text=time_str,
            text_color=COLORS["muted"][0],
            font=(FONT_FAMILY, 10)
        )
        self.time_label.pack(side="left", padx=8)
        
        # 气泡正文框
        self.bubble_frame = ctk.CTkFrame(
            self,
            fg_color=("#f1f5f9", "#1e293b"),
            corner_radius=14,
        )
        self.bubble_frame.pack(anchor="w", fill="x", padx=10, pady=(0, 5))
        
        self.text_label = ctk.CTkLabel(
            self.bubble_frame,
            text=text,
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 12),
            justify="left",
            wraplength=300
        )
        self.text_label.pack(padx=12, pady=8, anchor="w")
        
        self.bind("<Configure>", self._on_configure)
        
    def _on_configure(self, event):
        self.text_label.configure(wraplength=max(200, event.width - 40))
        
    def update_text(self, text: str):
        self.text_label.configure(text=text)
        
    def finalize(self, sender: str, time_str: str, text: str):
        self.sender = sender
        self.is_partial = False
        self.time_label.configure(text=time_str)
        self.text_label.configure(text=text)
        
        if sender == "面试官":
            avatar_fg = COLORS["blue"][0]
        else:
            avatar_fg = COLORS["green"][0]
        self.avatar.configure(text=sender, fg_color=avatar_fg)


class AITipCard(ctk.CTkFrame):
    def __init__(self, master, title: str, icon: str, accent_color: str, **kwargs):
        super().__init__(master, fg_color=("#ffffff", "#0d1b2d"), border_width=1, border_color=COLORS["border_soft"], corner_radius=12, **kwargs)
        
        # 左侧彩条
        self.accent_bar = ctk.CTkFrame(
            self,
            width=4,
            fg_color=accent_color,
            corner_radius=2
        )
        self.accent_bar.pack(side="left", fill="y", padx=(1, 5))
        
        # 内容容器
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        # 头部
        self.header = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.header.pack(fill="x", anchor="w", pady=(0, 5))
        
        self.icon_label = ctk.CTkLabel(
            self.header,
            text=icon,
            text_color=accent_color,
            font=(FONT_FAMILY, 15, "bold")
        )
        self.icon_label.pack(side="left")
        
        self.title_label = ctk.CTkLabel(
            self.header,
            text=title,
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 13, "bold")
        )
        self.title_label.pack(side="left", padx=8)
        
        self.body_text = ctk.CTkTextbox(
            self.content_frame,
            fg_color="transparent",
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 12),
            height=40,
            border_width=0,
            wrap="word",
            activate_scrollbars=False
        )
        self.body_text.pack(fill="both", expand=True)
        self.body_text.configure(state="disabled")
        
    def set_text(self, text: str):
        self.body_text.configure(state="normal")
        self.body_text.delete("1.0", "end")
        self.body_text.insert("1.0", text.strip())
        self.body_text.configure(state="disabled")
        
        num_lines = int(self.body_text.index("end-1c").split(".")[0])
        new_height = max(40, min(300, num_lines * 18 + 15))
        self.body_text.configure(height=new_height)


class FullAssistantApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.transcript_path = Path(args.transcript)
        self.review_path = Path(args.review)
        self.poll_ms = args.poll_ms
        self.hint_interval = args.hint_interval
        self.last_transcript = ""
        self.last_hint_source = ""
        self.last_hint_at = 0.0
        self.hint_running = False
        self.llm_request_version = 0
        self.question_turns = QuestionTurnQueue()
        self.question_fragments = QuestionFragmentBuffer()
        # 新增 RAG 引擎和相似问题缓存
        self.rag_engine = RAGEngine()
        self.question_cache = {}
        
        # 初始化 OpenAI 客户端单例与缓存，用于复用连接池及免除握手
        from openai import OpenAI
        self.llm_api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.llm_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        self.llm_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
        
        if self.llm_api_key:
            self.llm_client = OpenAI(api_key=self.llm_api_key, base_url=self.llm_base_url)
            # 在后台线程进行 TCP/TLS 连接预热
            threading.Thread(target=self._warmup_llm_connection, daemon=True).start()
        else:
            self.llm_client = None

        # 缓存一份均衡简历兜底；正常请求优先使用与当前问题动态检索出的片段。
        self.cached_resume_context = "无。"
        raw_resume = self.rag_engine.data["resume"].get("raw_text", "").strip()
        if raw_resume:
            self.cached_resume_context = extract_backend_profile(raw_resume)

        # 新增 ASR 后台线程状态与主线程 UI 队列
        self.asr_ui_queue = queue.Queue()
        self.asr_active = False
        self.asr_thread = None
        self.asr_loop = None
        self.committed_sentences = []
        self.llm_stream_buffer = ""
        self.latest_times = {}
        
        # 防抖定时器 ID
        self.debounce_timer_id = None
        
        self.hint_queue: queue.Queue[dict] = queue.Queue()
        self.review_queue: queue.Queue[str] = queue.Queue()
        self.started_pid = None

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.theme_var = tk.BooleanVar(master=self.root, value=True) # True 表示明亮模式
        self.root.title("实时面试训练与复盘助手")
        self.root.geometry("1050x660+30+30")
        self.root.minsize(920, 560)
        self.root.configure(fg_color=COLORS["window"])
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.topmost_var = tk.BooleanVar(master=self.root, value=True)
        self.pause_hint_var = tk.BooleanVar(master=self.root, value=False)
        self.device_var = tk.StringVar(master=self.root)
        self.status_var = tk.StringVar(master=self.root, value="就绪")

        self.root.attributes("-topmost", self.topmost_var.get())
        self.root.attributes("-alpha", 0.985)
        self._build_ui()
        self.root.after(60, self._apply_window_effects)
        self._load_devices(default=args.device)
        self._schedule()

        if args.autostart:
            self.root.after(300, self.start_transcribe)

    def _warmup_llm_connection(self) -> None:
        """后台预热大模型 HTTP 连接，完成 DNS/TCP/TLS 握手，使第一次真实提问秒级返回"""
        if not self.llm_client:
            return
        try:
            # 发起一个 1 token 哑请求以预热长连接通道
            self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                timeout=5.0
            )
            print("[Warmup] 大模型网络连接通道预热成功，已处于 Keep-Alive 状态！")
        except Exception as e:
            print(f"[Warmup] 预热大模型网络连接失败: {e}")

    def _build_ui(self) -> None:
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # 彻底干掉巨丑的外部边框和外轮廓：设置 corner_radius=0, border_width=0, grid padx/pady=0
        shell = ctk.CTkFrame(
            self.root,
            fg_color=COLORS["shell"],
            corner_radius=0,
            border_width=0,
        )
        shell.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        shell.grid_columnconfigure(0, weight=1)
        shell.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(shell, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(16, 8))
        header.grid_columnconfigure(1, weight=1)

        title_block = ctk.CTkFrame(header, fg_color="transparent")
        title_block.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            title_block,
            text="实时面试训练与复盘助手",
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 17, "bold"),
        ).pack(anchor="w")

        state_bar = ctk.CTkFrame(header, fg_color="transparent")
        state_bar.grid(row=0, column=1, sticky="e", padx=(18, 10))
        self.listen_dot = ctk.CTkLabel(
            state_bar,
            text="",
            width=10,
            height=10,
            corner_radius=8,
            fg_color=COLORS["subtle"],
        )
        self.listen_dot.pack(side="left", padx=(0, 8))
        self.listen_state_label = ctk.CTkLabel(
            state_bar,
            text="已停止",
            text_color=COLORS["muted"],
            font=(FONT_FAMILY, 12),
        )
        self.listen_state_label.pack(side="left")

        self.theme_switch = ctk.CTkSwitch(
            header,
            text="明亮模式",
            variable=self.theme_var,
            command=self.toggle_theme,
            width=80,
            switch_width=48,
            switch_height=24,
            corner_radius=14,
            fg_color="#cbd5e1",
            progress_color=COLORS["blue"][0],
            button_color="#f1f5f9",
            button_hover_color="#ffffff",
            text_color=COLORS["muted"],
            font=(FONT_FAMILY, 12),
        )
        self.theme_switch.grid(row=0, column=2, sticky="e", padx=(0, 15))

        self.topmost_switch = ctk.CTkSwitch(
            header,
            text="置顶",
            variable=self.topmost_var,
            command=self._apply_topmost,
            width=54,
            switch_width=48,
            switch_height=24,
            corner_radius=14,
            fg_color="#1e293b",
            progress_color=COLORS["cyan"][1],
            button_color="#e2e8f0",
            button_hover_color="#ffffff",
            text_color=COLORS["muted"],
            font=(FONT_FAMILY, 12),
        )
        self.topmost_switch.grid(row=0, column=3, sticky="e")

        # 极简 Toolbar，去掉臃肿背景卡片和 Labels，节省高度让内容区变大
        toolbar = ctk.CTkFrame(shell, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 10))
        toolbar.grid_columnconfigure(2, weight=1)

        self.device_combo = ctk.CTkComboBox(
            toolbar,
            variable=self.device_var,
            values=[],
            width=180,
            height=32,
            corner_radius=8,
            border_width=1,
            border_color=COLORS["border"],
            fg_color=COLORS["panel"],
            button_color="#2b4666",
            button_hover_color="#183452",
            dropdown_fg_color=COLORS["panel"],
            dropdown_hover_color="#1d314b",
            dropdown_text_color=COLORS["text"],
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 11),
            dropdown_font=(FONT_FAMILY, 11),
            state="readonly",
        )
        self.device_combo.grid(row=0, column=0, sticky="w")

        # 刷新按钮紧贴设备下拉框
        self.refresh_btn = self._button(toolbar, "刷新", self.refresh_devices)
        self.refresh_btn.configure(width=50, height=32, corner_radius=8)
        self.refresh_btn.grid(row=0, column=1, sticky="w", padx=(6, 0))

        action_bar = ctk.CTkFrame(toolbar, fg_color="transparent")
        action_bar.grid(row=0, column=2, sticky="e")
        self._button(action_bar, "资料库", self.open_profile_library_ui, variant="primary").pack(side="left", padx=3)
        
        self.transcribe_btn = self._button(action_bar, "开始录音", self.toggle_transcribe, variant="primary")
        self.transcribe_btn.configure(fg_color=COLORS["green"], hover_color=("#0c4a6e", "#10b981"))
        self.transcribe_btn.pack(side="left", padx=3)
        
        self._button(action_bar, "生成复盘", self.start_review).pack(side="left", padx=3)
        self._button(action_bar, "清空转录", self.reset_session).pack(side="left", padx=3)

        body = ctk.CTkFrame(shell, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 14))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(
            body,
            fg_color=COLORS["panel"],
            corner_radius=22,
            border_width=1,
            border_color=COLORS["border"],
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        left_header = ctk.CTkFrame(left, fg_color="transparent")
        left_header.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 12))
        ctk.CTkLabel(
            left_header,
            text="实时转录",
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 17, "bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            left_header,
            text="内存直传 · 毫秒响应",
            text_color=COLORS["subtle"],
            font=(FONT_FAMILY, 11),
        ).pack(side="right")
        
        # 左侧聊天对话框升级为 CTkScrollableFrame 气泡流
        self.transcript_scroll = ctk.CTkScrollableFrame(
            left,
            fg_color=COLORS["card"],
            border_width=1,
            border_color=COLORS["border_soft"],
            corner_radius=18,
            scrollbar_button_color="#24486f",
            scrollbar_button_hover_color="#2f5f8f",
        )
        self.transcript_scroll.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
        self.transcript_scroll.grid_columnconfigure(0, weight=1)
        self.chat_bubbles = []
        self.current_partial_bubble = None

        right = ctk.CTkFrame(
            body,
            fg_color=COLORS["panel"],
            corner_radius=22,
            border_width=1,
            border_color=COLORS["border"],
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        hint_top = ctk.CTkFrame(right, fg_color="transparent")
        hint_top.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 12))
        hint_top.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            hint_top,
            text="AI 提示卡",
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 17, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.hint_status = ctk.CTkLabel(
            hint_top,
            text="等待对话中",
            height=28,
            corner_radius=14,
            fg_color="#132d49",
            text_color=COLORS["cyan"],
            font=(FONT_FAMILY, 12, "bold"),
        )
        self.hint_status.grid(row=0, column=2, sticky="e", padx=(10, 0))
        self._button(hint_top, "刷新提示", self.force_hint, variant="primary").grid(
            row=0, column=3, sticky="e", padx=(8, 0)
        )
        self.pause_switch = ctk.CTkSwitch(
            hint_top,
            text="暂停",
            variable=self.pause_hint_var,
            switch_width=42,
            switch_height=22,
            corner_radius=14,
            fg_color="#1e293b",
            progress_color="#64748b",
            button_color="#e2e8f0",
            button_hover_color="#ffffff",
            text_color=COLORS["muted"],
            font=(FONT_FAMILY, 12),
        )
        self.pause_switch.grid(row=0, column=4, sticky="e", padx=(8, 0))

        # 右侧提示卡升级为 CTkScrollableFrame + 6个 AITipCard 实例组成的卡片组
        self.hint_scroll = ctk.CTkScrollableFrame(
            right,
            fg_color=COLORS["card"],
            border_width=1,
            border_color=COLORS["border_soft"],
            corner_radius=18,
            scrollbar_button_color="#24486f",
            scrollbar_button_hover_color="#2f5f8f",
        )
        self.hint_scroll.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
        self.hint_scroll.grid_columnconfigure(0, weight=1)
        
        # 实例化 6 个独立的莫兰迪色系 Accent 提示卡片
        self.tip_cards = {}
        sections_config = [
            ("可以直接说的回答", "✔", COLORS["blue"][0]),
            ("我的相关经历", "👤", COLORS["cyan"][0]),
            ("放到这家公司怎么用", "💼", "#4f46e5"),
            ("更完整的回答思路", "🎯", "#7c3aed"),
            ("可能追问", "❓", "#ea580c"),
            ("避坑提醒", "⚠", COLORS["red"][0])
        ]
        
        for idx, (title, icon, accent) in enumerate(sections_config):
            card = AITipCard(self.hint_scroll, title=title, icon=icon, accent_color=accent)
            card.grid(row=idx, column=0, sticky="ew", padx=8, pady=6)
            self.tip_cards[title] = card

        footer = ctk.CTkFrame(shell, fg_color="transparent")
        footer.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 20))
        footer.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(
            footer,
            textvariable=self.status_var,
            text_color=COLORS["muted"],
            anchor="w",
            font=(FONT_FAMILY, 12),
        )
        self.status_label.grid(row=0, column=0, sticky="ew")
        self._button(footer, "整理转录", self.clean_transcript_file, variant="ghost").grid(
            row=0, column=1, padx=(8, 0)
        )
        self._button(footer, "打开复盘", lambda: self.open_file(self.review_path), variant="ghost").grid(
            row=0, column=2, padx=(8, 0)
        )
        self._button(footer, "打开转录", lambda: self.open_file(self.transcript_path), variant="ghost").grid(
            row=0, column=3, padx=(8, 0)
        )

    def _button(self, parent: tk.Widget, text: str, command, variant: str = "neutral") -> ctk.CTkButton:
        palettes = {
            "primary": (COLORS["blue"], COLORS["blue_hover"], ("#ffffff", "#f8fafc")),
            "danger": (COLORS["red"], ("#be123c", "#ef7777"), ("#ffffff", "#ffe4e6")),
            "ghost": ("transparent", COLORS["button_hover"], COLORS["muted"]),
            "neutral": (COLORS["button"], COLORS["button_hover"], COLORS["text"]),
        }
        fg_color, hover_color, text_color = palettes.get(variant, palettes["neutral"])
        return ctk.CTkButton(
            parent,
            text=text,
            command=command,
            width=70,
            height=32,
            corner_radius=8,
            border_width=0,
            fg_color=fg_color,
            hover_color=hover_color,
            text_color=text_color,
            font=(FONT_FAMILY, 11, "bold"),
        )

    def _load_devices(self, default: str | None = None) -> None:
        devices = list_input_devices()
        self.device_combo.configure(values=[label for _, label in devices])
        if default:
            for device_id, label in devices:
                if device_id == str(default):
                    self.device_var.set(label)
                    break
        if not self.device_var.get() and devices:
            self.device_var.set(devices[0][1])

    def refresh_devices(self) -> None:
        current = self.device_var.get()
        self._load_devices()
        if current in self.device_combo.cget("values"):
            self.device_var.set(current)

    def selected_device_id(self) -> str | None:
        value = self.device_var.get()
        if not value:
            return None
        return value.split(" - ", 1)[0].strip()

    def toggle_transcribe(self) -> None:
        """一体化切换转录录音状态"""
        if not self.asr_active:
            self.start_transcribe()
        else:
            self.stop_transcribe()

    def start_transcribe(self) -> None:
        """主线程起 ASR 后台网络/录音线程，替代原来的 realtime_transcribe.py 子进程"""
        if self.asr_active:
            self.status_var.set("实时转录已在运行中")
            return

        self.asr_active = True
        device_id = self.selected_device_id()
        
        self.append_session_header()
        
        # 启动 asyncio ASR 后台线程
        self.asr_thread = threading.Thread(
            target=self.run_internal_asr_loop,
            args=(device_id,),
            daemon=True
        )
        self.asr_thread.start()
        
        self.status_var.set("实时转录已启动 (内部线程流式模式)")
        self._set_listening_state(True)
        # 更新切换按钮状态为“停止录音”（红色）
        if hasattr(self, "transcribe_btn"):
            self.transcribe_btn.configure(text="停止录音", fg_color=COLORS["red"][0], hover_color=("#991b1b", "#f43f5e"))

    def stop_transcribe(self) -> None:
        """安全停止 ASR 后台线程"""
        if not self.asr_active:
            self.status_var.set("实时转录未运行")
            return

        self.asr_active = False
        # 移除 asr_thread.join(timeout=1.0) 同步挂起，使 GUI 主线程立刻零等待返回。
        # ASR 后台守护线程（daemon=True）在 ASR_ACTIVE 变更为 False 后会自主安全退出，不占用主线程资源。
            
        self.status_var.set("实时转录已停止")
        self._set_listening_state(False)
        # 更新切换按钮状态为“开始录音”（绿色）
        if hasattr(self, "transcribe_btn"):
            self.transcribe_btn.configure(text="开始录音", fg_color=COLORS["green"][0], hover_color=("#0c4a6e", "#10b981"))

    def run_internal_asr_loop(self, device_id: str | None) -> None:
        """后台线程的 ASR 主循环"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.asr_loop = loop
        try:
            loop.run_until_complete(self._internal_asr_main(device_id))
        except Exception as e:
            self.asr_ui_queue.put({"type": "status", "text": f"ASR 异常退出: {e}"})
        finally:
            loop.close()
            self.asr_loop = None

    async def _internal_asr_main(self, device_id: str | None) -> None:
        import sounddevice as sd
        config = load_config()
        client = DoubaoASRClient(config)
        
        websocket = await client.connect()
        async_queue = asyncio.Queue(maxsize=100)
        loop = asyncio.get_running_loop()
        sequence = 2

        def enqueue_audio(chunk: bytes) -> None:
            try:
                loop.call_soon_threadsafe(async_queue.put_nowait, (chunk, time.perf_counter()))
            except asyncio.QueueFull:
                pass

        def audio_callback(indata, frames, time_info, status) -> None:
            enqueue_audio(bytes(indata))

        blocksize = int(config.sample_rate * 0.2)  # 200ms

        async def internal_receive_loop():
            tracker = TextDeltaTracker()
            current_sentence = ""
            last_recv_time = time.perf_counter()
            last_final_norm = ""
            last_final_time = 0.0
            server_managed_finalization = False

            def emit_final(text: str, now: float) -> None:
                nonlocal current_sentence, last_final_norm, last_final_time
                cleaned = clean_asr_text(text)
                normalized = normalize_question_key(cleaned)
                current_sentence = ""
                if not normalized:
                    return
                if normalized == last_final_norm and now - last_final_time < 3.0:
                    return
                self.asr_ui_queue.put({
                    "type": "asr_final",
                    "text": cleaned,
                    "time": now,
                })
                last_final_norm = normalized
                last_final_time = now
            
            while self.asr_active:
                try:
                    response = await asyncio.wait_for(client.receive_once(websocket), timeout=0.1)
                except asyncio.TimeoutError:
                    now = time.perf_counter()
                    idle_seconds = config.end_window_ms / 1000
                    fallback_seconds = max(5.0, idle_seconds * 2.5)
                    if current_sentence and not server_managed_finalization and now - last_recv_time >= idle_seconds:
                        emit_final(current_sentence, now)
                    elif current_sentence and now - last_recv_time >= fallback_seconds:
                        emit_final(current_sentence, now)
                    continue
                except Exception as e:
                    break

                payload = response.get("payload_msg")
                stt_receive_time = time.perf_counter()
                utterance = extract_latest_utterance(payload) if payload else None

                if utterance:
                    server_managed_finalization = True
                    latest_text, is_definite = utterance
                    current_sentence = latest_text
                    last_recv_time = stt_receive_time
                    self.asr_ui_queue.put({
                        "type": "asr_partial",
                        "delta": latest_text,
                        "current_sentence": current_sentence,
                        "time": stt_receive_time,
                    })
                    if is_definite or len(current_sentence) >= 80:
                        emit_final(current_sentence, stt_receive_time)
                    continue

                full_text = extract_text(payload) if payload else ""
                delta = tracker.update(full_text)
                if not delta:
                    continue
                last_recv_time = stt_receive_time
                current_sentence = join_chinese_fragments(current_sentence, delta)
                self.asr_ui_queue.put({
                    "type": "asr_partial",
                    "delta": delta,
                    "current_sentence": current_sentence,
                    "time": stt_receive_time,
                })
                if len(current_sentence) >= 80:
                    emit_final(current_sentence, stt_receive_time)

        receiver_task = asyncio.create_task(internal_receive_loop())

        try:
            with sd.RawInputStream(
                samplerate=config.sample_rate,
                channels=config.channel,
                dtype="int16",
                blocksize=blocksize,
                device=normalize_device(device_id),
                callback=audio_callback,
            ):
                while self.asr_active:
                    try:
                        chunk_data, timestamp_enqueued = await asyncio.wait_for(async_queue.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    
                    # 采集耗时打点
                    audio_collect_elapsed = (time.perf_counter() - timestamp_enqueued) * 1000
                    self.log_performance("Audio", f"音频采集耗时: {audio_collect_elapsed:.2f}ms")
                    
                    await client.send_audio(websocket, chunk_data, sequence=sequence)
                    sequence += 1
        finally:
            await client.send_audio(websocket, b"", sequence=sequence, is_last=True)
            await asyncio.sleep(0.5)
            receiver_task.cancel()
            await websocket.close()

    def _schedule(self) -> None:
        self.root.after(2000, self.refresh_transcript)
        self.root.after(50, self.consume_queues)

    def refresh_transcript(self) -> None:
        """非 ASR 状态下或者同步备份，读取 transcript.md 最后一页"""
        if not self.asr_active:
            text = read_clean_latest_session(self.transcript_path, tail_lines=80)
            if text != self.last_transcript:
                self.last_transcript = text
                
                # 清空旧气泡
                for widget in self.transcript_scroll.winfo_children():
                    widget.destroy()
                self.chat_bubbles.clear()
                self.current_partial_bubble = None
                
                if not text:
                    bubble = ChatMessageBubble(
                        self.transcript_scroll,
                        sender="系统",
                        time_str=datetime.now().strftime("%H:%M:%S"),
                        text="等待转录内容..."
                    )
                    bubble.pack(fill="x", anchor="w", padx=10, pady=4)
                    self.chat_bubbles.append(bubble)
                else:
                    lines = text.splitlines()
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        
                        # 尝试匹配时间戳 - [HH:MM:SS] 或 - HH:MM:SS
                        match = re.match(r"^-\s+(\d{2}:\d{2}:\d{2})\s+(.*)$", line)
                        if match:
                            time_str = match.group(1)
                            content = match.group(2).strip()
                        else:
                            time_str = datetime.now().strftime("%H:%M:%S")
                            content = line.strip("- ")
                            
                        # 判断身份
                        sender = "候选人"
                        if not self.is_candidate_answer(content):
                            sender = "面试官"
                            
                        bubble = ChatMessageBubble(
                            self.transcript_scroll,
                            sender=sender,
                            time_str=time_str,
                            text=content
                        )
                        bubble.pack(fill="x", anchor="w", padx=10, pady=4)
                        self.chat_bubbles.append(bubble)
                        
                self.transcript_scroll._parent_canvas.yview_moveto(1.0)
        self.root.after(2000, self.refresh_transcript)

    def force_hint(self) -> None:
        """刷新按钮强行触发"""
        if self.committed_sentences:
            last_text = self.committed_sentences[-1]
            self.trigger_ai_hint(last_text)
        else:
            text = read_clean_latest_session(self.transcript_path, tail_lines=1)
            if text:
                self.trigger_ai_hint(text)
            else:
                self.render_textbox("转录内容为空，无法生成提示")

    def is_candidate_answer(self, text: str) -> bool:
        """根据句法和称呼，判断当前句子是否为面试者的回答，而非面试官的问题"""
        if len(text) < 4:
            return False
            
        # 1. 优先提取强疑问语气特征（核心疑问词，防“项目/实习/缓存/数据库/线程”等名词误伤）
        has_question_mark = bool(re.search(r"[?？]", text))
        has_question_cue = bool(re.search(
            r"(什么|怎么|为什么|吗|呢|能否|能不能|是否|怎么看|介绍下|介绍一下|说一下|讲一下|区别|原理|难点|如何)", 
            text
        ))
        
        # 如果检测到核心疑问特征，必定是提问，绝不作为回答拦截
        if has_question_mark or has_question_cue:
            return False
            
        # 2. 核心代词智能启发：如果包含“我”、“我们”或“我的”，且绝无疑问特征，极大可能是候选人自己在作答
        if ("我" in text or "我们" in text) and not (has_question_mark or has_question_cue):
            return True
            
        # 3. 检查面试者陈述的典型句式前缀
        candidate_markers = [
            r"^我(来|先|简单)?(介绍|说|讲|回答)一下",
            r"^我(是负责|做过|使用|在|负责|主要负责|参与)",
            r"^(我的|我们|我们团队)项目",
            r"^我(觉得|认为|看法是)",
            r"^(结合|根据)我(的项目|经历|看法)",
            r"^我想(补充|说明|介绍)的是"
        ]
        for pattern in candidate_markers:
            if re.search(pattern, text, re.IGNORECASE):
                return True
                
        # 4. 统计文本中“我”的出现频次（不带疑问词）
        me_count = text.count("I") + text.count("我") + text.count("我们")
        if me_count >= 2:
            return True
            
        # 5. 如果长度较长（比如 > 80字）且完全没有疑问词，也判定为陈述性回答
        if len(text) > 80:
            return True
            
        return False

    def handle_asr_final(self, text: str) -> str | None:
        """Merge short VAD segments and commit as soon as the question is complete."""
        text = clean_asr_text(text)
        if not text or is_noise_text(text):
            return None

        completed = self.question_fragments.add(text)
        if self.debounce_timer_id is not None:
            self.root.after_cancel(self.debounce_timer_id)
            self.debounce_timer_id = None

        if completed:
            self._commit_asr_utterance(completed)
            return completed

        self.debounce_timer_id = self.root.after(1800, self._flush_question_fragments)
        return None

    def _commit_asr_utterance(self, text: str) -> None:
        perf_logger.start_session()

        now_str = datetime.now().strftime("%H:%M:%S")
        write_file_async(self.transcript_path, f"- {now_str} {text}\n")
        self.committed_sentences.append(text)
        
        # 重新启用候选人回答过滤，防止面试者自己说话刷新提示卡
        if self.is_candidate_answer(text):
            self.log_hint_event(f"Ignore candidate utterance for hint trigger: {text}")
            return
            
        self.trigger_ai_hint(text)

    def _flush_question_fragments(self) -> None:
        self.debounce_timer_id = None
        completed = self.question_fragments.flush()
        if not completed:
            return
        self._commit_asr_utterance(completed)

        if self.current_partial_bubble:
            sender = "候选人" if self.is_candidate_answer(completed) else "面试官"
            self.current_partial_bubble.finalize(
                sender,
                datetime.now().strftime("%H:%M:%S"),
                completed,
            )
            self.current_partial_bubble = None

    def trigger_ai_hint(self, question: str) -> None:
        """Queue complete questions so a new turn cannot overwrite the active one."""
        if self.pause_hint_var.get():
            self._set_hint_status("已暂停", "idle")
            return

        added = self.question_turns.submit(question)
        if not added:
            return
        if self.hint_running:
            self._set_hint_status(f"排队中 {len(self.question_turns.pending)}", "loading")
            self.log_hint_event(f"queued question: {question}")
            return
        self._start_next_question()

    def _start_next_question(self) -> None:
        question = self.question_turns.start_next()
        if not question:
            return

        self.llm_request_version += 1
        current_version = self.llm_request_version
        self.hint_running = True

        # 立即在队列中发送 llm_captured，实现 UI 0ms 秒级体感响应
        perf_logger.mark("captured_sent", "提示卡进入Captured状态(已发送llm_captured)")
        self.hint_queue.put({"type": "llm_captured", "version": current_version})

        # 只复用完全相同的问题，避免相似但不同的追问拿到旧答案。
        cache_key = normalize_question_key(question)
        cached_text = self.question_cache.get(cache_key)
        if cached_text:
            # 缓存命中，模拟流式吐字
            self.log_performance("RAG", "RAG检索耗时: 0.00ms (缓存命中)")
            self.log_performance("LLM_First", "首字返回耗时: 0.00ms (缓存命中)")
            self.log_performance("LLM_Full", "完整回答耗时: 0.00ms (缓存命中)")
            
            def push_cached_stream(version):
                self.hint_queue.put({"type": "llm_start", "version": version, "elapsed_first": 0.0})
                chunk_size = 10
                for idx in range(0, len(cached_text), chunk_size):
                    if version != self.llm_request_version:
                        return
                    self.hint_queue.put({"type": "llm_chunk", "version": version, "text": cached_text[idx:idx+chunk_size]})
                    time.sleep(0.03)
                self.hint_queue.put({"type": "llm_done", "version": version, "elapsed_full": 0.0, "question": question})
                
            threading.Thread(target=push_cached_stream, args=(current_version,), daemon=True).start()
            return

        # 将 RAG 与大模型生成统一扔入后台线程执行，彻底卸载主线程压力
        self.log_hint_event(f"trigger LLM for question: {question} (version {current_version})")
        threading.Thread(
            target=self._call_llm_stream_with_rag,
            args=(question, current_version),
            daemon=True
        ).start()

    def _call_llm_stream_with_rag(self, question: str, version: int) -> None:
        # 后台 RAG 检索与上下文拼接
        perf_logger.mark("rag_search_start", "RAG 相似片段检索开始")
        rag_start = time.perf_counter()
        rag_res = self.rag_engine.retrieve_all(question)
        rag_elapsed = (time.perf_counter() - rag_start) * 1000
        self.log_performance("RAG", f"RAG检索耗时: {rag_elapsed:.2f}ms")
        perf_logger.mark("rag_search_end", f"RAG 检索完成 (检索到 {len(rag_res['resume'])}简历/{len(rag_res['jd'])}JD/{len(rag_res['company'])}公司片段)")
        
        # 如果在检索完毕后，版本已经被抢占，直接退出
        if version != self.llm_request_version:
            return
            
        retrieved_resume = []
        seen_resume = set()
        for chunk in rag_res["resume"]:
            normalized = re.sub(r"\s+", "", chunk).lower()
            if normalized and normalized not in seen_resume:
                seen_resume.add(normalized)
                retrieved_resume.append(chunk.strip())
        relevant_resume = "\n\n".join(f"- {chunk[:500]}" for chunk in retrieved_resume)
        resume_context = f"【简历总览】\n{self.cached_resume_context}"
        if relevant_resume:
            resume_context += f"\n\n【当前问题相关片段】\n{relevant_resume}"
        jd_context = "\n".join(f"- {c[:100]}" for c in rag_res["jd"]) if rag_res["jd"] else "无。"
        company_context = "\n".join(f"- {c[:100]}" for c in rag_res["company"]) if rag_res["company"] else "无。"
        
        prompt = (
            f"资料：\n"
            f"【简历】\n{resume_context}\n"
            f"【JD】\n{jd_context}\n"
            f"【公司】\n{company_context}\n\n"
            f"当前问题：\n{question}"
        )

        # 客户端兜底初始化机制
        if not self.llm_client:
            self.llm_api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            self.llm_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
            self.llm_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
            if self.llm_api_key:
                from openai import OpenAI
                self.llm_client = OpenAI(api_key=self.llm_api_key, base_url=self.llm_base_url)

        if not self.llm_client:
            if version == self.llm_request_version:
                self.hint_queue.put({"type": "llm_error", "version": version, "error": "缺少 DEEPSEEK_API_KEY，请在.env中填写。"})
            return
            
        system_prompt = (
            "你是一个专业的面试辅助AI。你必须结合用户提供的【简历】、【JD】、【公司】资料，针对面试对话生成提示卡。\n"
            "【生成规则】\n"
            "1. 绝不虚构求职者未去过的公司或未做过的项目。必须按当前问题选择最相关的真实经历，不能固定套用某一家公司的经历；多项都相关时按相关性说明。\n"
            "2. 可以在真实经历基础上补充合理技术细节，但要明确区分已做过的内容与可采用的方案。\n"
            "3. 绝对禁止堆砌无意义的空泛套话，只输出直接可见的纯文本，不要带有任何 Markdown 块标记。\n"
            "4. 严格区分【实习经历】（如：在徐工、南京数之赢等公司的实习岗位）与【项目经历】（如：渔船作业行为识别系统、智聘AI系统等独立的科研或个人研发项目）。绝对禁止将独立的项目经历张冠李戴挂靠到实习公司下（例如：禁止说在南京数之赢实习期间做渔船作业系统，除非简历中有此明确挂靠关系）。两者必须完全隔离、分类清晰表述。\n"
            "5. 绝对禁止将某个实习公司（如南京数之赢）的专属技术职责（如多级缓存、索引优化等数据开发职责）张冠李戴挂靠到另一个实习公司（如徐工产品服务/业务支持）名下。必须根据简历总览中的精确对应关系描述，各公司职责各司其职，切忌混淆不同公司的实习内容。\n\n"
            "请严格按照以下格式直接输出：\n\n"
            "【可以直接说的回答】\n(100 - 180 字左右，自然口语化，展现技术实力，直接照着说)\n\n"
            "【我的相关经历】\n(按实习经历或项目经历分类清晰展示，如“【项目经历】xxx系统，担任核心开发...”或“【实习经历】xxx公司 - 数据开发实习生”。绝不把独立项目说成是实习项目！不相关时说明可迁移能力)\n\n"
            "【放到这家公司怎么用】\n(说明这段技术理解或经历如何迁移到进入该公司后的具体业务和技术栈如 Java/Spring Cloud/SaaS 等)\n\n"
            "【更完整的回答思路】\n问题本身 → 自身经历 → 公司应用 (简要串联)\n\n"
            "【可能追问】\n1. (追问1)\n2. (追问2)\n\n"
            "【避坑提醒】\n(哪些话不要说，容易在哪里被追问细节)"
        )
        
        llm_start_time = time.perf_counter()
        first_byte_received = False
        full_text_buffer = ""
        
        try:
            # 发起连接前检查
            if version != self.llm_request_version:
                return
                
            perf_logger.mark("ai_request_start", "向大模型发起连接创建请求")
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                stream=True,
                temperature=0.2,
                max_tokens=700,
            )

            
            for chunk in response:
                if version != self.llm_request_version:
                    break
                if not self.asr_active and len(full_text_buffer) == 0:
                    break
                delta = chunk.choices[0].delta.content if chunk.choices else ""
                if delta:
                     now = time.perf_counter()
                     if not first_byte_received:
                         first_byte_received = True
                         elapsed_first = (now - llm_start_time) * 1000
                         perf_logger.mark("ai_first_chunk", "大模型首字(First Chunk)已返回")
                         self.log_performance("LLM_First", f"首字返回耗时: {elapsed_first:.2f}ms")
                         self.hint_queue.put({"type": "llm_start", "version": version, "elapsed_first": elapsed_first})
                         
                     full_text_buffer += delta
                     self.hint_queue.put({"type": "llm_chunk", "version": version, "text": delta})
                     
            # 如果打断了，不触发 done 逻辑
            if version != self.llm_request_version:
                return
                
            elapsed_full = (time.perf_counter() - llm_start_time) * 1000
            self.log_performance("LLM_Full", f"完整回答耗时: {elapsed_full:.2f}ms")
            perf_logger.mark("ai_response_done", "大模型流式输出完毕")
            self.hint_queue.put({
                "type": "llm_done", 
                "version": version,
                "elapsed_full": elapsed_full, 
                "full_text": full_text_buffer,
                "question": question
            })
        except Exception as e:
            if version == self.llm_request_version:
                self.hint_queue.put({"type": "llm_error", "version": version, "error": str(e)})

    def consume_queues(self) -> None:
        """主消费队列，频率调高到 50ms 以响应顺畅的流式和 STT"""
        # 1. ASR 队列消费
        try:
            while True:
                msg = self.asr_ui_queue.get_nowait()
                msg_type = msg.get("type")
                if msg_type == "asr_partial":
                    current = msg.get("current_sentence", "")
                    if self.question_fragments.pending:
                        current = join_chinese_fragments(self.question_fragments.pending, current)
                    
                    if self.current_partial_bubble is None:
                        now_str = datetime.now().strftime("%H:%M:%S")
                        self.current_partial_bubble = ChatMessageBubble(
                            self.transcript_scroll,
                            sender="正在转录...",
                            time_str=now_str,
                            text=current,
                            is_partial=True
                        )
                        self.current_partial_bubble.pack(fill="x", anchor="w", padx=10, pady=4)
                        self.chat_bubbles.append(self.current_partial_bubble)
                    else:
                        self.current_partial_bubble.update_text(current)
                        
                    self.transcript_scroll._parent_canvas.yview_moveto(1.0)
                    
                    elapsed_partial = (time.perf_counter() - msg.get("time", 0.0)) * 1000
                    self.log_performance("STT_Partial", f"partial result 返回耗时: {elapsed_partial:.2f}ms")
                elif msg_type == "asr_final":
                    final_text = msg.get("text", "")
                    now_str = datetime.now().strftime("%H:%M:%S")
                    completed_text = self.handle_asr_final(final_text)
                    display_text = completed_text or self.question_fragments.pending or final_text
                    sender = "候选人" if self.is_candidate_answer(display_text) else "面试官"

                    if self.current_partial_bubble:
                        if completed_text:
                            self.current_partial_bubble.finalize(sender, now_str, display_text)
                            self.current_partial_bubble = None
                        else:
                            self.current_partial_bubble.update_text(display_text)
                    else:
                        bubble = ChatMessageBubble(
                            self.transcript_scroll,
                            sender=sender if completed_text else "正在转录...",
                            time_str=now_str,
                            text=display_text,
                            is_partial=not bool(completed_text),
                        )
                        bubble.pack(fill="x", anchor="w", padx=10, pady=4)
                        self.chat_bubbles.append(bubble)
                        if not completed_text:
                            self.current_partial_bubble = bubble

                    self.transcript_scroll._parent_canvas.yview_moveto(1.0)

                    elapsed_final = (time.perf_counter() - msg.get("time", 0.0)) * 1000
                    self.log_performance("STT", f"语音识别耗时: {elapsed_final:.2f}ms")
                elif msg_type == "status":
                    self.status_var.set(msg.get("text", ""))
        except queue.Empty:
            pass

        # 2. LLM 队列消费
        try:
            while True:
                msg = self.hint_queue.get_nowait()
                msg_type = msg.get("type")
                msg_version = msg.get("version", 0)
                
                # 如果当前消息的版本与最新请求版本不一致，直接丢弃该消息
                if msg_version != self.llm_request_version:
                    continue
                    
                if msg_type == "llm_captured":
                    for card in self.tip_cards.values():
                        card.set_text("已捕获问题，正在生成回答...")
                    self._set_hint_status("分析中...", "loading")
                    perf_logger.mark("ui_captured_rendered", "提示卡Captured状态已渲染(显示正在生成回答...)")
                elif msg_type == "llm_start":
                    self.llm_stream_buffer = ""
                    for card in self.tip_cards.values():
                        card.set_text("")
                    self._set_hint_status("分析中...", "loading")
                    perf_logger.mark("ui_stream_start", "UI开始流式接收并清除占位符")
                elif msg_type == "llm_chunk":
                    chunk = msg.get("text", "")
                    self.llm_stream_buffer += chunk
                    
                    # 耗时统计打点 [UI] 界面刷新耗时
                    ui_start = time.perf_counter()
                    self.parse_and_distribute_chunks(self.llm_stream_buffer)
                    ui_elapsed = (time.perf_counter() - ui_start) * 1000
                    self.log_performance("UI", f"界面刷新耗时: {ui_elapsed:.2f}ms")
                elif msg_type == "llm_done":
                    self.hint_running = False
                    self._set_hint_status("已生成", "ready")
                    self.parse_and_distribute_chunks(self.llm_stream_buffer)
                    perf_logger.mark("ui_final_rendered", "提示卡最终高亮内容重绘刷新完毕")
                    
                    q = msg.get("question", "")
                    if q:
                        self.question_cache[normalize_question_key(q)] = self.llm_stream_buffer
                    self.question_turns.finish_active()
                    self.update_status_time_display()
                    self.root.after(10, self._start_next_question)
                elif msg_type == "llm_error":
                    self.hint_running = False
                    self._set_hint_status("LLM 错误", "idle")
                    self.render_textbox(f"LLM 错误: {msg.get('error')}")
                    self.question_turns.finish_active()
                    self.root.after(10, self._start_next_question)
        except queue.Empty:
            pass

        try:
            while True:
                path = self.review_queue.get_nowait()
                self.status_var.set(f"复盘已生成：{path}")
                CTkMessagebox(title="复盘完成", message=f"已生成复盘：\n{path}", icon="check")
        except queue.Empty:
            pass
            
        self.root.after(20, self.consume_queues)

    def parse_and_distribute_chunks(self, buffer: str) -> None:
        """多板块流式解析器：将 LLM 生成的富文本按板块实时解析并分发更新到对应的 Accent 卡片中"""
        sections = [
            "【可以直接说的回答】",
            "【我的相关经历】",
            "【放到这家公司怎么用】",
            "【更完整的回答思路】",
            "【可能追问】",
            "【避坑提醒】"
        ]
        
        # 找到每个 Section 在 buffer 中的绝对索引位置
        positions = []
        for sec in sections:
            idx = buffer.find(sec)
            if idx != -1:
                positions.append((sec, idx))
                
        # 按照出现位置升序排序
        positions.sort(key=lambda x: x[1])
        
        # 切割各 Section 之间的内容，并分发更新到 tip_cards 中
        for i in range(len(positions)):
            sec_name, start_idx = positions[i]
            content_start = start_idx + len(sec_name)
            # 内容的终点是下一个 section 的起点，若无，则是 buffer 末尾
            if i + 1 < len(positions):
                content_end = positions[i+1][1]
            else:
                content_end = len(buffer)
                
            content = buffer[content_start:content_end].strip()
            
            # 卡片名称即为 title (除去左右括号)
            card_key = sec_name.strip("【】")
            if card_key in self.tip_cards:
                self.tip_cards[card_key].set_text(content)

    def render_textbox(self, text: str) -> None:
        """兜底错误或提示渲染：将信息展示在最顶层的回答卡片中"""
        if "可以直接说的回答" in self.tip_cards:
            self.tip_cards["可以直接说的回答"].set_text(text)

    def open_profile_library_ui(self) -> None:
        """弹出面试资料库 Toplevel 窗口"""
        library_win = ctk.CTkToplevel(self.root)
        library_win.title("面试资料库管理")
        library_win.geometry("640x700+100+100")
        library_win.configure(fg_color=COLORS["window"])
        library_win.transient(self.root)
        library_win.grab_set()

        ctk.CTkLabel(
            library_win,
            text="面试资料库管理",
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 20, "bold")
        ).pack(pady=(18, 5))
        
        ctk.CTkLabel(
            library_win,
            text="上传简历、岗位 JD 和公司信息后将自动切片。AI 提示卡生成时会自动结合最相关的资料片段，杜绝瞎编。",
            text_color=COLORS["muted"],
            font=(FONT_FAMILY, 11),
            wraplength=580
        ).pack(pady=(0, 15))

        scroll = ctk.CTkScrollableFrame(
            library_win,
            fg_color=COLORS["panel"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=15,
            width=580,
            height=480
        )
        scroll.pack(padx=20, pady=5, fill="both", expand=True)
        scroll.grid_columnconfigure(0, weight=1)

        self._build_library_item(scroll, "resume", "上传我的简历 (支持 PDF/DOCX/TXT)", 0)
        self._build_library_item(scroll, "jd", "上传岗位 JD (支持 PDF/DOCX/TXT)", 1)
        self._build_library_item(scroll, "company", "上传公司信息 / 官网介绍 (支持 PDF/DOCX/TXT)", 2)

        summary_frame = ctk.CTkFrame(library_win, fg_color="transparent")
        summary_frame.pack(pady=15, fill="x", padx=30)

        summary_var = tk.StringVar()
        def update_summary():
            s = self.rag_engine.get_summary()
            summary_var.set(f"资料摘要：简历切片 x{s['resume_chunks']} | JD切片 x{s['jd_chunks']} | 公司切片 x{s['company_chunks']}")
            
        update_summary()

        summary_label = ctk.CTkLabel(
            summary_frame,
            textvariable=summary_var,
            text_color=COLORS["cyan"],
            font=(FONT_FAMILY, 12, "bold")
        )
        summary_label.pack(side="left")

        def clear_all():
            msg = CTkMessagebox(title="清空确认", message="确定要清空全部资料库吗？", icon="question", option_1="是", option_2="否")
            if msg.get() == "是":
                self.rag_engine.clear_library()
                update_summary()
                CTkMessagebox(title="成功", message="已清空本地资料库", icon="check")

        btn_clear = self._button(summary_frame, "清空资料库", clear_all, variant="danger")
        btn_clear.configure(width=100)
        btn_clear.pack(side="right", padx=5)

        self._button(summary_frame, "关闭", library_win.destroy, variant="neutral").pack(side="right", padx=5)

    def _build_library_item(self, parent: tk.Widget, category: str, title: str, row: int) -> None:
        frame = ctk.CTkFrame(
            parent,
            fg_color=COLORS["panel_deep"],
            border_width=1,
            border_color=COLORS["border_soft"],
            corner_radius=12
        )
        frame.grid(row=row, column=0, sticky="ew", pady=8, padx=5)
        frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            frame,
            text=title,
            text_color=COLORS["text"],
            font=(FONT_FAMILY, 13, "bold")
        ).grid(row=0, column=0, sticky="w", padx=15, pady=(10, 5))

        txt_box = ctk.CTkTextbox(
            frame,
            width=500,
            height=90,
            fg_color=COLORS["card"],
            text_color=COLORS["text"],
            border_width=1,
            border_color=COLORS["border_soft"],
            corner_radius=8,
            font=(FONT_FAMILY, 11)
        )
        txt_box.grid(row=1, column=0, sticky="ew", padx=15, pady=5)

        raw_text = self.rag_engine.data[category].get("raw_text", "")
        if raw_text:
            txt_box.insert("1.0", raw_text)

        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.grid(row=2, column=0, sticky="ew", padx=15, pady=(5, 10))

        file_path_label = ctk.CTkLabel(
            btn_frame,
            text="未选择文件",
            text_color=COLORS["subtle"],
            font=(FONT_FAMILY, 11)
        )
        file_path_label.pack(side="left")

        def choose_and_upload():
            from tkinter import filedialog
            path = filedialog.askopenfilename(
                title="选择资料文件",
                filetypes=[("支持的文件", "*.pdf *.docx *.doc *.txt"), ("PDF 文件", "*.pdf"), ("Word 文件", "*.docx *.doc"), ("文本文件", "*.txt")]
            )
            if path:
                path = Path(path)
                file_path_label.configure(text=f"已选: {path.name}", text_color=COLORS["green"])
                try:
                    self.rag_engine.update_profile_from_file(category, path)
                    if category == "resume":
                        raw_resume = self.rag_engine.data["resume"].get("raw_text", "").strip()
                        self.cached_resume_context = extract_backend_profile(raw_resume) if raw_resume else "无。"
                    txt_box.delete("1.0", "end")
                    txt_box.insert("1.0", self.rag_engine.data[category].get("raw_text", ""))
                    CTkMessagebox(title="成功", message=f"文件解析并切片成功，生成 {len(self.rag_engine.data[category]['chunks'])} 个片段", icon="check")
                except Exception as e:
                    CTkMessagebox(title="解析失败", message=f"无法解析该文件: {e}", icon="cancel")

        def save_text():
            content = txt_box.get("1.0", "end-1c").strip()
            self.rag_engine.update_profile(category, content)
            if category == "resume":
                self.cached_resume_context = extract_backend_profile(content) if content else "无。"
            CTkMessagebox(title="成功", message=f"文本保存成功，切分成 {len(self.rag_engine.data[category]['chunks'])} 个片段", icon="check")

        self._button(btn_frame, "选择文件并上传", choose_and_upload, variant="neutral").pack(side="right", padx=5)

        self._button(btn_frame, "保存文本", save_text, variant="primary").pack(side="right", padx=5)

    def log_performance(self, tag: str, message: str) -> None:
        """性能分析耗时写 performance.log"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        
        val_match = re.search(r"(\d+\.\d+|\d+)ms", message)
        if val_match:
            self.latest_times[tag] = val_match.group(0)
            
        perf_log = LOG_DIR / "performance.log"
        write_file_async(perf_log, f"[{now}] [{tag}] {message}\n")

    def update_status_time_display(self) -> None:
        """底部状态栏显示核心耗时"""
        times = self.latest_times
        rag_time = times.get("RAG", "0ms")
        stt = times.get("STT", "0ms")
        first = times.get("LLM_First", "0ms")
        full = times.get("LLM_Full", "0ms")
        ui = times.get("UI", "0ms")
        
        status_text = f"就绪 | STT: {stt} | RAG: {rag_time} | LLM首字: {first} | LLM完整: {full} | UI刷新: {ui}"
        self.status_var.set(status_text)

    def clean_transcript_file(self) -> None:
        cleaned = read_clean_transcript(self.transcript_path)
        clean_path = BASE_DIR / "transcript_clean.md"
        clean_path.write_text(cleaned + ("\n" if cleaned else ""), encoding="utf-8")
        self.status_var.set(f"已清理转录：{clean_path}")

    def reset_session(self) -> None:
        archive_dir = BASE_DIR / "transcripts"
        archive_dir.mkdir(exist_ok=True)
        if self.transcript_path.exists() and self.transcript_path.stat().st_size > 0:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            archive_path = archive_dir / f"transcript-{stamp}.md"
            shutil.copy2(self.transcript_path, archive_path)
        self.transcript_path.write_text(
            f"## Session {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            encoding="utf-8",
        )
        self.last_transcript = ""
        self.committed_sentences = []
        self.llm_request_version += 1
        self.hint_running = False
        self.question_turns.clear()
        self.question_fragments.clear()
        if self.debounce_timer_id is not None:
            self.root.after_cancel(self.debounce_timer_id)
            self.debounce_timer_id = None
        self.llm_stream_buffer = ""
        
        # 清空聊天气泡流窗口和卡片内容
        for widget in self.transcript_scroll.winfo_children():
            widget.destroy()
        self.chat_bubbles.clear()
        self.current_partial_bubble = None
        
        # 增加一个初始系统提示气泡
        bubble = ChatMessageBubble(
            self.transcript_scroll,
            sender="系统",
            time_str=datetime.now().strftime("%H:%M:%S"),
            text="等待转录内容..."
        )
        bubble.pack(fill="x", anchor="w", padx=10, pady=4)
        self.chat_bubbles.append(bubble)
        
        # 清空右侧 6 维提示卡卡片
        for card in self.tip_cards.values():
            card.set_text("")
        self._set_hint_status("等待对话中", "idle")
        self.status_var.set("已开始新会话，旧转录已归档")

    def append_session_header(self) -> None:
        write_file_async(self.transcript_path, f"\n\n## Session {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.last_transcript = ""

    def start_review(self) -> None:
        self.status_var.set("正在生成复盘...")
        threading.Thread(target=self.review_worker, daemon=True).start()

    def review_worker(self) -> None:
        self.review_queue.put(generate_review(self.transcript_path, self.review_path))

    def open_file(self, path: Path) -> None:
        if not path.exists():
            CTkMessagebox(title="文件不存在", message=str(path), icon="warning")
            return
        os.startfile(path)

    def _set_listening_state(self, active: bool) -> None:
        if not hasattr(self, "listen_dot"):
            return
        self.listen_dot.configure(fg_color=COLORS["green"] if active else COLORS["subtle"])
        self.listen_state_label.configure(
            text="正在监听" if active else "已停止",
            text_color=("#0f766e" if active else "#475569") if self.theme_var.get() else ("#22c55e" if active else "#93a4b8")
        )

    def _set_hint_status(self, text: str, state: str) -> None:
        palettes = {
            "loading": (("#e0f2fe", "#17365a"), ("#0369a1", "#bfdbfe")), # 亮色:淡蓝底蓝字, 暗色:深蓝底淡蓝字
            "ready": (("#ccfbf1", "#123c3f"), ("#0f766e", "#99f6e4")),   # 亮色:淡绿底绿字, 暗色:深绿底淡绿字
            "idle": (("#f1f5f9", "#132d49"), ("#475569", "#22d3ee")),    # 亮色:浅灰底灰字, 暗色:深灰底浅青字
        }
        colors = palettes.get(state, palettes["idle"])
        fg_color = colors[0][0] if self.theme_var.get() else colors[0][1]
        text_color = colors[1][0] if self.theme_var.get() else colors[1][1]
        self.hint_status.configure(text=text, fg_color=fg_color, text_color=text_color)

    def _apply_window_effects(self) -> None:
        if os.name != "nt":
            return
        try:
            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            rounded = ctypes.c_int(2)
            dark_mode = ctypes.c_int(1)
            backdrop = ctypes.c_int(3)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(rounded), ctypes.sizeof(rounded))
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_mode), ctypes.sizeof(dark_mode))
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop))
        except Exception:
            pass

    def _apply_topmost(self) -> None:
        self.root.attributes("-topmost", bool(self.topmost_var.get()))

    def toggle_theme(self) -> None:
        """一键日间与夜间模式切换"""
        if self.theme_var.get():
            ctk.set_appearance_mode("light")
        else:
            ctk.set_appearance_mode("dark")
        self._set_listening_state(self.asr_active)

    def log_hint_event(self, message: str) -> None:
        now = datetime.now().strftime("%H:%M:%S")
        write_file_async(HINT_LOG, f"[{now}] {message}\n")

    def close(self) -> None:
        self.asr_active = False
        if self.asr_thread and self.asr_thread.is_alive():
            self.asr_thread.join(timeout=1.0)
        if FULL_PID.exists():
            FULL_PID.unlink()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="完整桌面版：实时转录、提示卡、面试复盘。")
    parser.add_argument("--transcript", default=str(BASE_DIR / "transcript.md"), help="转录文件路径。")
    parser.add_argument("--review", default=str(BASE_DIR / "review.md"), help="复盘输出文件。")
    parser.add_argument("--device", default=None, help="默认音频输入设备 ID。")
    parser.add_argument("--poll-ms", type=int, default=1000, help="转录刷新间隔。")
    parser.add_argument("--hint-interval", type=float, default=6.0, help="提示卡最小刷新间隔秒数。")
    parser.add_argument("--no-autostart", dest="autostart", action="store_false", help="打开界面但不自动开始转录。")
    parser.set_defaults(autostart=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    LOG_DIR.mkdir(exist_ok=True)
    FULL_PID.write_text(str(os.getpid()), encoding="ascii")
    FullAssistantApp(args).run()


if __name__ == "__main__":
    main()
