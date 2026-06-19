import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from doubao_asr_client import BASE_DIR, load_dotenv
from transcript_utils import read_clean_transcript


REVIEW_SYSTEM_PROMPT = """你是一个面试训练复盘助手。

你只根据用户提供的转录文本进行复盘，不编造简历、岗位或公司信息。
如果转录文本明显不是面试内容，也要如实说明内容不足。

输出 Markdown，结构必须简洁：

# 面试复盘

## 总体判断
- 一句话总结表现。

## 识别到的问题
- 按条列出面试官问题；无法确认时写“未识别到明确面试问题”。

## 回答质量
- 评价表达是否清楚、是否有结论、是否有例子、是否有结果。

## 薄弱点
- 最多 5 条。

## 下一轮练习
- 最多 5 条，给具体练习动作。

## 可优化回答模板
- 给 1 到 3 个极短模板。
"""


def call_deepseek_markdown(transcript: str) -> str:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return "# 面试复盘\n\n缺少 DEEPSEEK_API_KEY，无法生成复盘。"

    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip() or "deepseek-v4-flash"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": f"请根据下面转录生成面试训练复盘：\n\n{transcript}"},
        ],
        "temperature": 0.25,
        "max_tokens": 1800,
    }
    request = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        return f"# 面试复盘\n\nDeepSeek API HTTP {error.code}: {detail[:300]}"
    except Exception as error:
        return f"# 面试复盘\n\nDeepSeek API 调用失败：{type(error).__name__}: {error}"

    content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
    return content.strip() or "# 面试复盘\n\n模型未返回内容。"


def generate_review(transcript_path: Path, output_path: Path) -> str:
    transcript = read_clean_transcript(transcript_path)
    if not transcript:
        review = "# 面试复盘\n\n暂无可复盘的转录内容。"
    else:
        review = call_deepseek_markdown(transcript[-12000:])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"<!-- generated_at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} -->\n\n"
    output_path.write_text(header + review + "\n", encoding="utf-8")
    return str(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="根据 transcript.md 生成面试复盘 Markdown。")
    parser.add_argument("--transcript", default=str(BASE_DIR / "transcript.md"), help="转录文件路径。")
    parser.add_argument("--output", default=str(BASE_DIR / "review.md"), help="复盘输出文件。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = generate_review(Path(args.transcript), Path(args.output))
    print(f"已写入：{output}")


if __name__ == "__main__":
    main()
