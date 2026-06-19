import argparse
from pathlib import Path

from doubao_asr_client import BASE_DIR
from transcript_utils import read_clean_transcript


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="清理 transcript.md 中的重复片段和明显噪声。")
    parser.add_argument("--input", default=str(BASE_DIR / "transcript.md"), help="原始转录文件。")
    parser.add_argument("--output", default=str(BASE_DIR / "transcript_clean.md"), help="清理后的输出文件。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source = Path(args.input)
    target = Path(args.output)
    cleaned = read_clean_transcript(source)
    target.write_text(cleaned + ("\n" if cleaned else ""), encoding="utf-8")
    print(f"已写入：{target}")


if __name__ == "__main__":
    main()
