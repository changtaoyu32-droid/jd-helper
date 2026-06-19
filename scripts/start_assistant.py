import argparse
import sys

from full_assistant import FullAssistantApp
from doubao_asr_client import BASE_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="兼容入口：启动完整桌面版实时转录助手。")
    parser.add_argument("--transcript", default=str(BASE_DIR / "transcript.md"), help="转录输出文件。")
    parser.add_argument("--review", default=str(BASE_DIR / "review.md"), help="复盘输出文件。")
    parser.add_argument("--device", default=None, help="麦克风设备 ID 或名称；不填使用系统默认输入。")
    parser.add_argument("--poll-ms", type=int, default=1000, help="转录刷新间隔。")
    parser.add_argument("--hint-interval", type=float, default=6.0, help="提示卡最小刷新间隔秒数。")
    parser.add_argument("--no-transcribe", action="store_true", help="只打开界面，不自动启动实时转录。")
    parser.add_argument("--chunk-ms", type=int, default=200, help="兼容旧参数，完整版会忽略该参数。")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Reuse the old launcher arguments, but route everything to the maintained full UI.
    full_args = argparse.Namespace(
        transcript=args.transcript,
        review=args.review,
        device=args.device,
        poll_ms=args.poll_ms,
        hint_interval=args.hint_interval,
        autostart=not args.no_transcribe,
    )
    FullAssistantApp(full_args).run()


if __name__ == "__main__":
    sys.exit(main())
