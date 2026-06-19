import argparse
import asyncio
from pathlib import Path

from doubao_asr_client import DoubaoASRClient, DoubaoASRError, load_config, read_audio_file_chunks


def print_delta(delta: str, _full_text: str) -> None:
    """Print only newly recognized text so repeated ASR updates stay readable."""
    print(delta, flush=True)


async def run_test(args: argparse.Namespace) -> None:
    config = load_config()
    chunks = read_audio_file_chunks(
        Path(args.audio),
        sample_rate=config.sample_rate,
        channel=config.channel,
        bits=config.bits,
        chunk_ms=args.chunk_ms,
    )
    client = DoubaoASRClient(config)
    print("正在连接豆包流式语音识别 WebSocket...")
    print("开始发送本地音频分片，实时返回文本如下：")
    final_text = await client.transcribe_chunks(
        chunks,
        on_delta=print_delta,
        realtime_pace_seconds=0 if args.no_pace else args.chunk_ms / 1000,
    )
    print("\n===== 最终转录结果 =====")
    print(final_text or "未识别到文本")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="测试豆包流式语音识别 2.0 WebSocket。")
    parser.add_argument("audio", help="本地音频文件；优先 16kHz/16bit/单声道 wav，也支持 pcm；安装 ffmpeg 后支持 mp3/m4a 等。")
    parser.add_argument("--chunk-ms", type=int, default=200, help="每个音频分片毫秒数，默认 200。")
    parser.add_argument("--no-pace", action="store_true", help="不按真实时间等待，尽快发送音频。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(run_test(args))
    except DoubaoASRError as error:
        print(f"测试失败：{error}")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
