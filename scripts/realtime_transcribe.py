import argparse
import asyncio
import contextlib
import re
from datetime import datetime
from pathlib import Path

from doubao_asr_client import BASE_DIR, DoubaoASRClient, DoubaoASRError, TextDeltaTracker, extract_text, load_config
from transcript_utils import clean_asr_text, is_noise_text, join_chinese_fragments, normalize_for_dedupe


SENTENCE_END_RE = re.compile(r"[。！？!?]$")
QUESTION_PARTICLE_RE = re.compile(r"(吗|嘛|呢)$")


def append_transcript(transcript_path: Path, text: str) -> None:
    """Append one recognized text delta to transcript.md with a local timestamp."""
    text = clean_asr_text(text)
    if is_noise_text(text):
        return
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%H:%M:%S")
    with transcript_path.open("a", encoding="utf-8") as file:
        file.write(f"- {now} {text}\n")


class TranscriptBuffer:
    """Merge short ASR deltas into readable utterances before writing files."""

    def __init__(self, transcript_path: Path, idle_flush_seconds: float = 1.4) -> None:
        self.transcript_path = transcript_path
        self.idle_flush_seconds = idle_flush_seconds
        self.buffer = ""
        self.last_update = 0.0

    def add(self, text: str, now: float) -> list[str]:
        flushed: list[str] = []
        cleaned = clean_asr_text(text)
        if not cleaned:
            return flushed

        for part in cleaned.splitlines():
            part = part.strip()
            if not part or is_noise_text(part):
                continue

            if self.buffer and self._should_start_new_utterance(part, now):
                flushed.extend(self.flush())
            self.buffer = join_chinese_fragments(self.buffer, part)
            self.last_update = now

            if self._should_flush_now():
                flushed.extend(self.flush())
        return flushed

    def flush_if_idle(self, now: float) -> list[str]:
        if self.buffer and self.last_update and now - self.last_update >= self.idle_flush_seconds:
            return self.flush()
        return []

    def flush(self) -> list[str]:
        text = clean_asr_text(self.buffer)
        self.buffer = ""
        if not text or is_noise_text(text):
            return []
        append_transcript(self.transcript_path, text)
        return [text]

    def _should_start_new_utterance(self, part: str, now: float) -> bool:
        if self.last_update and now - self.last_update > 2.8:
            return True
        if SENTENCE_END_RE.search(self.buffer):
            return True
        if len(normalize_for_dedupe(self.buffer)) >= 48:
            return True
        return False

    def _should_flush_now(self) -> bool:
        normalized = normalize_for_dedupe(self.buffer)
        if SENTENCE_END_RE.search(self.buffer):
            return True
        if QUESTION_PARTICLE_RE.search(self.buffer) and len(normalized) >= 8:
            return True
        return len(normalized) >= 64


def normalize_device(device: str | None):
    """Use numeric device IDs as integers while still allowing device names."""
    if device is None or str(device).strip() == "":
        return None
    value = str(device).strip()
    return int(value) if value.isdigit() else value


async def receive_loop(client: DoubaoASRClient, websocket, transcript_path: Path) -> None:
    tracker = TextDeltaTracker()
    writer = TranscriptBuffer(transcript_path)
    loop = asyncio.get_running_loop()
    while True:
        try:
            response = await asyncio.wait_for(client.receive_once(websocket), timeout=0.5)
        except asyncio.TimeoutError:
            for line in writer.flush_if_idle(loop.time()):
                print(line, flush=True)
            continue
        payload = response.get("payload_msg")
        delta = tracker.update(extract_text(payload) if payload else "")
        if delta:
            for line in writer.add(delta, loop.time()):
                print(line, flush=True)
        if response.get("is_last_package"):
            for line in writer.flush():
                print(line, flush=True)
            break


async def run_realtime(args: argparse.Namespace) -> None:
    try:
        import sounddevice as sd
    except ImportError as error:
        raise DoubaoASRError("缺少 sounddevice，请先运行：pip install sounddevice") from error

    if args.list_devices:
        print(sd.query_devices())
        return

    config = load_config()
    client = DoubaoASRClient(config)
    transcript_path = Path(args.output) if args.output else BASE_DIR / "transcript.md"
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_session_heading:
        with transcript_path.open("a", encoding="utf-8") as file:
            file.write(f"\n\n## Session {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    websocket = await client.connect()
    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
    loop = asyncio.get_running_loop()
    sequence = 2

    def enqueue_audio(chunk: bytes) -> None:
        try:
            queue.put_nowait(chunk)
        except asyncio.QueueFull:
            print("音频队列已满，已丢弃一个分片。", flush=True)

    def audio_callback(indata, frames, time_info, status) -> None:
        # This callback runs in PortAudio's thread; push bytes back to asyncio safely.
        if status:
            print(f"麦克风状态：{status}", flush=True)
        loop.call_soon_threadsafe(enqueue_audio, bytes(indata))

    blocksize = int(config.sample_rate * args.chunk_ms / 1000)
    receiver = asyncio.create_task(receive_loop(client, websocket, transcript_path))
    print(f"实时转录已启动，写入：{transcript_path}")
    print("按 Ctrl+C 停止。")

    try:
        with sd.RawInputStream(
            samplerate=config.sample_rate,
            channels=config.channel,
            dtype="int16",
            blocksize=blocksize,
            device=normalize_device(args.device),
            callback=audio_callback,
        ):
            stop_at = loop.time() + args.duration if args.duration else None
            while True:
                if stop_at and loop.time() >= stop_at:
                    break
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                await client.send_audio(websocket, chunk, sequence=sequence)
                sequence += 1
    finally:
        await client.send_audio(websocket, b"", sequence=sequence, is_last=True)
        await asyncio.sleep(1)
        receiver.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await receiver
        await websocket.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="麦克风实时转录到 transcript.md。")
    parser.add_argument("--output", default=str(BASE_DIR / "transcript.md"), help="转录输出文件，默认 transcript.md。")
    parser.add_argument("--chunk-ms", type=int, default=200, help="麦克风分片毫秒数，默认 200。")
    parser.add_argument("--device", default=None, help="sounddevice 设备 ID 或名称。")
    parser.add_argument("--duration", type=float, default=None, help="自动录制秒数；不填则一直录到 Ctrl+C。")
    parser.add_argument("--list-devices", action="store_true", help="列出本机麦克风/音频设备后退出。")
    parser.add_argument("--no-session-heading", action="store_true", help="不自动写入新的 Session 标题。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(run_realtime(args))
    except DoubaoASRError as error:
        print(f"实时转录失败：{error}")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\n实时转录已停止。")


if __name__ == "__main__":
    main()
