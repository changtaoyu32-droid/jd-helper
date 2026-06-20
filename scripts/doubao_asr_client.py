import asyncio
from collections import deque
from difflib import SequenceMatcher
import gzip
import inspect
import json
import os
import re
import shutil
import subprocess
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from transcript_utils import clean_asr_text, is_noise_text, normalize_for_dedupe


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_WS_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"

PROTOCOL_VERSION = 0b0001
DEFAULT_HEADER_SIZE = 0b0001

FULL_CLIENT_REQUEST = 0b0001
AUDIO_ONLY_REQUEST = 0b0010
FULL_SERVER_RESPONSE = 0b1001
SERVER_ACK = 0b1011
SERVER_ERROR_RESPONSE = 0b1111

NO_SEQUENCE = 0b0000
POS_SEQUENCE = 0b0001
NEG_WITH_SEQUENCE = 0b0011

NO_SERIALIZATION = 0b0000
JSON_SERIALIZATION = 0b0001

NO_COMPRESSION = 0b0000
GZIP_COMPRESSION = 0b0001


class DoubaoASRError(RuntimeError):
    """Raised when the ASR websocket cannot be used safely."""


@dataclass
class DoubaoASRConfig:
    ws_url: str
    resource_id: str
    api_key: str = ""
    app_key: str = ""
    access_key: str = ""
    sample_rate: int = 16000
    bits: int = 16
    channel: int = 1
    end_window_ms: int = 1200
    enable_second_pass: bool = True
    enable_lid: bool = True
    enable_ddc: bool = True
    hotwords: tuple[str, ...] = ()
    boosting_table_id: str = ""

    @property
    def chunk_bytes_per_100ms(self) -> int:
        return int(self.sample_rate * self.channel * (self.bits / 8) * 0.1)


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Load simple KEY=VALUE pairs from .env without adding a hard dependency."""
    path = env_path or BASE_DIR / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config() -> DoubaoASRConfig:
    """Read Doubao ASR settings from .env and validate the required fields."""
    load_dotenv()

    def env_bool(name: str, default: bool) -> bool:
        value = os.getenv(name, "").strip().lower()
        if not value:
            return default
        return value not in {"0", "false", "no", "off"}

    hotwords = tuple(
        dict.fromkeys(
            word.strip()
            for word in re.split(r"[,，;；\n]+", os.getenv("DOUBAO_HOTWORDS", ""))
            if word.strip()
        )
    )[:50]
    try:
        end_window_ms = int(os.getenv("DOUBAO_END_WINDOW_MS", "1200"))
    except ValueError:
        end_window_ms = 1200

    config = DoubaoASRConfig(
        api_key=os.getenv("DOUBAO_API_KEY", "").strip(),
        app_key=os.getenv("DOUBAO_APP_KEY", "").strip(),
        access_key=os.getenv("DOUBAO_ACCESS_KEY", "").strip(),
        resource_id=os.getenv("DOUBAO_RESOURCE_ID", "").strip(),
        ws_url=os.getenv("DOUBAO_WS_URL", "").strip() or DEFAULT_WS_URL,
        end_window_ms=max(800, min(end_window_ms, 5000)),
        enable_second_pass=env_bool("DOUBAO_ENABLE_SECOND_PASS", True),
        enable_lid=env_bool("DOUBAO_ENABLE_LID", True),
        enable_ddc=env_bool("DOUBAO_ENABLE_DDC", True),
        hotwords=hotwords,
        boosting_table_id=os.getenv("DOUBAO_BOOSTING_TABLE_ID", "").strip(),
    )

    missing = []
    if not config.resource_id:
        missing.append("DOUBAO_RESOURCE_ID")
    if not config.api_key and not (config.app_key and config.access_key):
        missing.append("DOUBAO_API_KEY 或 DOUBAO_APP_KEY + DOUBAO_ACCESS_KEY")
    if missing:
        raise DoubaoASRError(
            "缺少豆包 ASR 配置："
            + "、".join(missing)
            + "。请复制 .env.example 为 .env 后填写，不要把密钥写进代码。"
        )
    return config


def generate_header(
    message_type: int = FULL_CLIENT_REQUEST,
    message_type_specific_flags: int = NO_SEQUENCE,
    serial_method: int = JSON_SERIALIZATION,
    compression_type: int = GZIP_COMPRESSION,
    reserved_data: int = 0x00,
) -> bytearray:
    """Build the 4-byte binary v3 protocol header used by the ASR websocket."""
    return bytearray(
        [
            (PROTOCOL_VERSION << 4) | DEFAULT_HEADER_SIZE,
            (message_type << 4) | message_type_specific_flags,
            (serial_method << 4) | compression_type,
            reserved_data,
        ]
    )


def _sequence_bytes(sequence: int) -> bytes:
    return sequence.to_bytes(4, "big", signed=True)


def build_json_frame(payload: dict, sequence: int = 1) -> bytes:
    """Create the initial full-client request frame with gzipped JSON config."""
    body = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    frame = generate_header(
        message_type=FULL_CLIENT_REQUEST,
        message_type_specific_flags=POS_SEQUENCE,
        serial_method=JSON_SERIALIZATION,
        compression_type=GZIP_COMPRESSION,
    )
    frame.extend(_sequence_bytes(sequence))
    frame.extend(len(body).to_bytes(4, "big"))
    frame.extend(body)
    return bytes(frame)


def build_audio_frame(audio_chunk: bytes, sequence: int, is_last: bool = False) -> bytes:
    """Create an audio-only frame; audio is raw PCM and gzip-compressed."""
    body = gzip.compress(audio_chunk)
    signed_sequence = -abs(sequence) if is_last else abs(sequence)
    frame = generate_header(
        message_type=AUDIO_ONLY_REQUEST,
        message_type_specific_flags=NEG_WITH_SEQUENCE if is_last else POS_SEQUENCE,
        serial_method=NO_SERIALIZATION,
        compression_type=GZIP_COMPRESSION,
    )
    frame.extend(_sequence_bytes(signed_sequence))
    frame.extend(len(body).to_bytes(4, "big"))
    frame.extend(body)
    return bytes(frame)


def parse_response(data: bytes) -> dict:
    """Parse one binary response frame from the Doubao ASR websocket."""
    if not isinstance(data, (bytes, bytearray)):
        return {"message_type": "text", "payload_msg": str(data)}
    if len(data) < 4:
        raise DoubaoASRError(f"ASR 返回帧过短：{len(data)} bytes")

    header_size = (data[0] & 0x0F) * 4
    message_type = data[1] >> 4
    flags = data[1] & 0x0F
    serialization_method = data[2] >> 4
    compression = data[2] & 0x0F
    payload = data[header_size:]

    result = {
        "message_type": message_type,
        "flags": flags,
        "is_last_package": bool(flags & 0x02),
    }

    if flags & 0x01 and len(payload) >= 4:
        result["payload_sequence"] = int.from_bytes(payload[:4], "big", signed=True)
        payload = payload[4:]

    payload_msg = None
    if message_type == FULL_SERVER_RESPONSE:
        if len(payload) >= 4:
            result["payload_size"] = int.from_bytes(payload[:4], "big", signed=False)
            payload_msg = payload[4:]
    elif message_type == SERVER_ACK:
        if len(payload) >= 4:
            result["ack_sequence"] = int.from_bytes(payload[:4], "big", signed=True)
        if len(payload) >= 8:
            result["payload_size"] = int.from_bytes(payload[4:8], "big", signed=False)
            payload_msg = payload[8:]
    elif message_type == SERVER_ERROR_RESPONSE:
        if len(payload) >= 8:
            result["code"] = int.from_bytes(payload[:4], "big", signed=False)
            result["payload_size"] = int.from_bytes(payload[4:8], "big", signed=False)
            payload_msg = payload[8:]
    else:
        payload_msg = payload

    if payload_msg:
        if compression == GZIP_COMPRESSION:
            payload_msg = gzip.decompress(payload_msg)
        if serialization_method == JSON_SERIALIZATION:
            payload_msg = json.loads(payload_msg.decode("utf-8"))
        else:
            try:
                payload_msg = payload_msg.decode("utf-8")
            except UnicodeDecodeError:
                pass
        result["payload_msg"] = payload_msg

    if message_type == SERVER_ERROR_RESPONSE:
        raise DoubaoASRError(f"豆包 ASR 服务端错误：{result.get('code')} {result.get('payload_msg')}")
    return result


def build_start_payload(config: DoubaoASRConfig, uid: str) -> dict:
    """Create the ASR session config; raw PCM from microphone/file is sent later."""
    request = {
        "model_name": "bigmodel",
        "enable_punc": True,
        "enable_itn": True,
        "enable_ddc": config.enable_ddc,
        "enable_nonstream": config.enable_second_pass,
        "enable_lid": config.enable_lid,
        "show_utterances": True,
        "result_type": "single",
        "end_window_size": config.end_window_ms,
    }
    corpus = {}
    if config.boosting_table_id:
        corpus["boosting_table_id"] = config.boosting_table_id
    if config.hotwords:
        context = {"hotwords": [{"word": word} for word in config.hotwords]}
        corpus["context"] = json.dumps(context, ensure_ascii=False)
    if corpus:
        request["corpus"] = corpus

    return {
        "user": {"uid": uid},
        "audio": {
            "format": "pcm",
            "rate": config.sample_rate,
            "sample_rate": config.sample_rate,
            "bits": config.bits,
            "channel": config.channel,
            "codec": "raw",
        },
        "request": request,
    }


def extract_text(payload: object) -> str:
    """Extract the most useful transcript text from known ASR response shapes."""
    if not isinstance(payload, dict):
        return ""

    result = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    utterances = result.get("utterances") if isinstance(result, dict) else None
    if isinstance(utterances, list):
        texts = [str(item.get("text", "")).strip() for item in utterances if isinstance(item, dict)]
        joined = "\n".join(text for text in texts if text)
        if joined:
            return joined

    for key in ("text", "transcript"):
        value = result.get(key) if isinstance(result, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def extract_latest_utterance(payload: object) -> tuple[str, bool] | None:
    """Return the latest server utterance and whether the second pass finalized it."""
    if not isinstance(payload, dict):
        return None
    result = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    utterances = result.get("utterances") if isinstance(result, dict) else None
    if not isinstance(utterances, list):
        return None
    for item in reversed(utterances):
        if not isinstance(item, dict):
            continue
        text = clean_asr_text(str(item.get("text", "")))
        if text:
            return text, bool(item.get("definite", False))
    return None


class TextDeltaTracker:
    """Keep console/file output readable when ASR returns accumulated text."""

    def __init__(self) -> None:
        self.last_full_text = ""
        self.recent_delta_norms: deque[str] = deque(maxlen=80)

    def update(self, full_text: str) -> str:
        current = clean_asr_text(full_text)
        previous = self.last_full_text
        if not current:
            return ""

        if not previous:
            delta = current
        elif self._same_or_covered(previous, current):
            delta = ""
        elif current.startswith(previous):
            delta = current[len(previous) :].strip()
        elif self._looks_like_revised_buffer(previous, current):
            delta = self._tail_after_previous(previous, current)
        else:
            overlap = self._longest_overlap(previous, current)
            delta = current[overlap:].strip() if overlap else current

        self.last_full_text = current
        delta = clean_asr_text(delta)
        if is_noise_text(delta):
            return ""
        normalized = normalize_for_dedupe(delta)
        if normalized in self.recent_delta_norms:
            return ""
        self.recent_delta_norms.append(normalized)
        return delta

    def _same_or_covered(self, previous: str, current: str) -> bool:
        prev_norm = normalize_for_dedupe(previous)
        cur_norm = normalize_for_dedupe(current)
        return cur_norm == prev_norm or cur_norm in prev_norm

    def _looks_like_revised_buffer(self, previous: str, current: str) -> bool:
        prev_norm = normalize_for_dedupe(previous)
        cur_norm = normalize_for_dedupe(current)
        if len(prev_norm) < 20 or len(cur_norm) < 20:
            return False
        ratio = SequenceMatcher(None, prev_norm, cur_norm).ratio()
        if ratio < 0.78:
            return False
        return len(cur_norm) <= int(len(prev_norm) * 1.35) + 40

    def _tail_after_previous(self, previous: str, current: str) -> str:
        prev_norm = normalize_for_dedupe(previous)
        cur_norm = normalize_for_dedupe(current)
        if len(cur_norm) <= len(prev_norm) + 6:
            return ""

        matcher = SequenceMatcher(None, previous, current)
        candidates = [
            block.b + block.size
            for block in matcher.get_matching_blocks()
            if block.size >= 8 and block.a + block.size >= int(len(previous) * 0.65)
        ]
        start = max(candidates) if candidates else min(len(previous), len(current))
        return current[start:].strip()

    def _longest_overlap(self, previous: str, current: str, min_chars: int = 8) -> int:
        limit = min(len(previous), len(current))
        for size in range(limit, min_chars - 1, -1):
            if previous[-size:] == current[:size]:
                return size
        return 0


def iter_with_last(chunks: Iterable[bytes]) -> Iterator[tuple[bytes, bool]]:
    iterator = iter(chunks)
    try:
        previous = next(iterator)
    except StopIteration:
        return
    for item in iterator:
        yield previous, False
        previous = item
    yield previous, True


def iter_pcm_chunks_from_bytes(data: bytes, chunk_size: int) -> Iterator[bytes]:
    for start in range(0, len(data), chunk_size):
        chunk = data[start : start + chunk_size]
        if chunk:
            yield chunk


def convert_with_ffmpeg(audio_path: Path, sample_rate: int, channel: int) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise DoubaoASRError(
            "音频不是 16kHz/16bit/单声道 WAV/PCM，且未找到 ffmpeg。"
            "请安装 ffmpeg，或先转换：ffmpeg -i input.mp3 -ac 1 -ar 16000 -f s16le output.pcm"
        )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        str(channel),
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="ignore").strip()
        raise DoubaoASRError(f"ffmpeg 转换音频失败：{stderr or completed.returncode}")
    return completed.stdout


def read_audio_file_chunks(
    audio_path: Path,
    sample_rate: int = 16000,
    channel: int = 1,
    bits: int = 16,
    chunk_ms: int = 200,
) -> Iterator[bytes]:
    """Yield raw PCM chunks suitable for the streaming ASR websocket."""
    if not audio_path.exists():
        raise DoubaoASRError(f"音频文件不存在：{audio_path}")

    bytes_per_sample = bits // 8
    chunk_size = int(sample_rate * channel * bytes_per_sample * chunk_ms / 1000)

    if audio_path.suffix.lower() == ".pcm":
        with audio_path.open("rb") as file:
            while True:
                chunk = file.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        return

    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wav:
                is_expected = (
                    wav.getframerate() == sample_rate
                    and wav.getnchannels() == channel
                    and wav.getsampwidth() == bytes_per_sample
                )
                if is_expected:
                    frames_per_chunk = int(sample_rate * chunk_ms / 1000)
                    while True:
                        chunk = wav.readframes(frames_per_chunk)
                        if not chunk:
                            break
                        yield chunk
                    return
        except wave.Error:
            pass

    pcm = convert_with_ffmpeg(audio_path, sample_rate=sample_rate, channel=channel)
    yield from iter_pcm_chunks_from_bytes(pcm, chunk_size)


def _describe_connect_error(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    if status:
        return (
            f"WebSocket 握手失败，HTTP {status}。请检查 DOUBAO_RESOURCE_ID 是否已开通、"
            "鉴权字段是否匹配当前控制台，以及 DOUBAO_WS_URL 是否正确。"
        )
    return f"WebSocket 连接失败：{type(error).__name__}: {error}"


class DoubaoASRClient:
    def __init__(self, config: DoubaoASRConfig) -> None:
        self.config = config

    def _headers(self, request_id: str) -> dict:
        headers = {
            "X-Api-Resource-Id": self.config.resource_id,
            "X-Api-Connect-Id": request_id,
            "X-Api-Request-Id": request_id,
        }
        if self.config.api_key:
            headers["X-Api-Key"] = self.config.api_key
        else:
            headers["X-Api-App-Key"] = self.config.app_key
            headers["X-Api-Access-Key"] = self.config.access_key
        return headers

    async def connect(self):
        """Open the websocket with headers compatible with common websockets versions."""
        import websockets

        request_id = str(uuid.uuid4())
        kwargs = {
            "max_size": 100_000_000,
            "ping_interval": 20,
            "ping_timeout": 20,
        }
        header_arg = "additional_headers"
        try:
            if "additional_headers" not in inspect.signature(websockets.connect).parameters:
                header_arg = "extra_headers"
        except (TypeError, ValueError):
            header_arg = "extra_headers"
        kwargs[header_arg] = self._headers(request_id)

        try:
            websocket = await websockets.connect(self.config.ws_url, **kwargs)
        except Exception as error:
            raise DoubaoASRError(_describe_connect_error(error)) from error

        payload = build_start_payload(self.config, uid=request_id)
        await websocket.send(build_json_frame(payload, sequence=1))
        return websocket

    async def send_audio(self, websocket, chunk: bytes, sequence: int, is_last: bool = False) -> None:
        await websocket.send(build_audio_frame(chunk, sequence=sequence, is_last=is_last))

    async def receive_once(self, websocket) -> dict:
        return parse_response(await websocket.recv())

    async def drain_responses(
        self,
        websocket,
        tracker: TextDeltaTracker,
        on_delta: Optional[Callable[[str, str], None]] = None,
        timeout: float = 0.05,
    ) -> bool:
        """Drain currently available server messages and return True if final."""
        saw_last = False
        while True:
            try:
                response = await asyncio.wait_for(self.receive_once(websocket), timeout=timeout)
            except asyncio.TimeoutError:
                break
            payload = response.get("payload_msg")
            full_text = extract_text(payload)
            delta = tracker.update(full_text)
            if delta and on_delta:
                on_delta(delta, full_text)
            saw_last = saw_last or response.get("is_last_package", False)
        return saw_last

    async def transcribe_chunks(
        self,
        chunks: Iterable[bytes],
        on_delta: Optional[Callable[[str, str], None]] = None,
        realtime_pace_seconds: float = 0.2,
        final_timeout_seconds: float = 6.0,
    ) -> str:
        """Send local PCM chunks to ASR and return the final accumulated text."""
        tracker = TextDeltaTracker()
        websocket = await self.connect()
        sequence = 2
        sent_any = False
        try:
            await self.drain_responses(websocket, tracker, on_delta, timeout=1.0)
            for chunk, is_last in iter_with_last(chunks):
                sent_any = True
                await self.send_audio(websocket, chunk, sequence=sequence, is_last=is_last)
                sequence += 1
                await self.drain_responses(websocket, tracker, on_delta, timeout=0.05)
                if realtime_pace_seconds > 0:
                    await asyncio.sleep(realtime_pace_seconds)
            if not sent_any:
                await self.send_audio(websocket, b"", sequence=sequence, is_last=True)

            deadline = asyncio.get_running_loop().time() + final_timeout_seconds
            while asyncio.get_running_loop().time() < deadline:
                saw_last = await self.drain_responses(websocket, tracker, on_delta, timeout=0.5)
                if saw_last:
                    break
            return tracker.last_full_text
        finally:
            await websocket.close()
