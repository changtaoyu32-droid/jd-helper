import argparse
import ctypes
import os
import signal
import subprocess
import time
from pathlib import Path

from doubao_asr_client import BASE_DIR


PID_FILES = [
    BASE_DIR / "logs" / "full_assistant.pid",
    BASE_DIR / "logs" / "realtime_transcribe.pid",
]


def stop_pid(pid: int, wait_seconds: float) -> str:
    if not is_process_running(pid):
        return f"PID {pid} 未运行"

    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as error:
            return f"PID {pid} 未运行：{error}"

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if not is_process_running(pid):
            return f"PID {pid} 已停止"
        time.sleep(0.2)
    return f"PID {pid} 已发送停止信号"


def is_process_running(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited_information, False, pid)
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_from_pid_file(pid_path: Path, wait_seconds: float) -> str:
    if not pid_path.exists():
        return f"{pid_path.name} 不存在"
    try:
        pid = int(pid_path.read_text(encoding="ascii").strip())
    except ValueError:
        return f"{pid_path.name} 内容不是 PID"
    return stop_pid(pid, wait_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="停止实时转录和桌面助手。")
    parser.add_argument("--wait", type=float, default=3.0, help="等待进程退出的秒数。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for pid_path in PID_FILES:
        print(stop_from_pid_file(pid_path, args.wait))


if __name__ == "__main__":
    main()
