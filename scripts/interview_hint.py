import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from doubao_asr_client import BASE_DIR, load_dotenv
from transcript_utils import read_clean_latest_session, split_recent_sentences


QUESTION_CUE_RE = re.compile(
    r"[?？]|"
    r"(什么|怎么|为什么|吗|呢|能否|能不能|可以|是否|介绍|说一下|讲一下|解释|区别|原理|"
    r"项目|实习|难点|优缺点|遇到|处理|怎么看|工程师|缓存|Redis|数据库|线程|进程|算法)"
)
QUESTION_START_RE = re.compile(
    r"(请|你知道|什么是|什么叫|为什么|怎么|如何|能否|能不能|可以|是否|介绍|说一下|讲一下|"
    r"解释|区别|原理|项目|实习|难点|优缺点|遇到|处理|怎么看|工程师|缓存|Redis|数据库|线程|进程|算法)"
)


SYSTEM_PROMPT = """你是一个实时面试训练与复盘助手。

你的任务是根据实时转录文本，判断当前内容是否包含面试官提出的问题。如果是问题，请结合用户简历、岗位 JD、公司信息，生成极短的提示卡。

规则：
1. 必须简短、直接、实时。
2. 不要长篇分析。
3. 不要先解释思路，先给结论。
4. 不要编造用户简历里没有的经历。
5. 如果问题不完整，输出 need_hint=false。
6. 如果不是问题，输出 need_hint=false。
7. 如果是技术问题，优先给定义、原理、关键词。
8. 如果是项目问题，优先给项目背景、个人职责、技术方法、结果价值。
9. 如果是 HR 问题，回答要积极、稳定、职业化。
10. answer 不超过 50 字。
11. keywords 最多 3 个。
12. 输出必须是 JSON，不要输出 Markdown。
13. 仅用于面试训练与复盘，不生成隐瞒式作弊话术；缺少简历/JD/公司信息时不要编造。

输出格式：
{
  "need_hint": true,
  "question_type": "技术问题/项目问题/HR问题/公司匹配/反问建议/其他",
  "answer": "一句话直接结论",
  "keywords": ["关键词1", "关键词2", "关键词3"],
  "suggestion": "一句话补充建议",
  "follow_up_question": "一个可以反问面试官的问题"
}

不需要提示时输出：
{
  "need_hint": false,
  "reason": "继续听"
}
"""


def json_print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def read_recent_transcript(path: Path, max_chars: int, sentence_count: int) -> str:
    text = read_clean_latest_session(path)
    return split_recent_sentences(text, sentence_count=sentence_count, max_chars=max_chars)


def read_latest_question_context(path: Path, max_chars: int = 700) -> str:
    """Find the latest question-like utterance instead of sending all recent chatter."""
    text = read_clean_latest_session(path)
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        if len(line) >= 4 and QUESTION_CUE_RE.search(line):
            return extract_latest_question_fragment(line)[-max_chars:]
    return ""


def extract_latest_question_fragment(text: str) -> str:
    """Keep the last question span from noisy ASR text before calling DeepSeek."""
    parts = [part.strip() for part in re.split(r"[。！？!?？]\s*", text) if part.strip()]
    candidates = parts or [text.strip()]
    for candidate in reversed(candidates):
        if QUESTION_CUE_RE.search(candidate):
            match = QUESTION_START_RE.search(candidate)
            if match and len(candidate) - match.start() >= 4:
                candidate = candidate[match.start() :]
            return candidate.strip(" ，,。！？!?？")
    return text.strip()


def call_deepseek(prompt: str) -> dict:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return {"need_hint": False, "reason": "缺少 DEEPSEEK_API_KEY"}

    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip() or "deepseek-v4-flash"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "请判断下面最新转录是否包含面试官问题，并只输出 JSON。"
                    "请忽略口误、闲聊和无关噪声，只针对最后一个完整面试问题生成提示卡。"
                    "如果它是问题，必须给出提示卡；如果只是闲聊或问题不完整，need_hint=false。\n\n"
                    f"最新转录：\n{prompt}"
                ),
            },
        ],
        "temperature": 0.2,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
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
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        return {"need_hint": False, "reason": f"DeepSeek API HTTP {error.code}: {detail[:160]}"}
    except Exception as error:
        return {"need_hint": False, "reason": f"DeepSeek API 调用失败：{type(error).__name__}: {error}"}

    content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
    try:
        parsed = parse_json_content(content)
    except json.JSONDecodeError:
        return {"need_hint": False, "reason": "DeepSeek 未返回合法 JSON"}
    return normalize_hint(parsed)


def parse_json_content(content: str) -> dict:
    """Parse strict JSON first, then fall back to the first object in the text."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def normalize_hint(payload: dict) -> dict:
    if payload.get("need_hint") is not True:
        return {"need_hint": False, "reason": payload.get("reason", "继续听")}
    keywords = payload.get("keywords", [])
    if not isinstance(keywords, list):
        keywords = []
    return {
        "need_hint": True,
        "question_type": str(payload.get("question_type", "其他")),
        "answer": str(payload.get("answer", ""))[:50],
        "keywords": [str(item) for item in keywords[:3]],
        "suggestion": str(payload.get("suggestion", "")),
        "follow_up_question": str(payload.get("follow_up_question", "")),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="读取 transcript.md 最近内容，生成面试训练提示卡 JSON。")
    parser.add_argument("--transcript", default=str(BASE_DIR / "transcript.md"), help="转录文件路径。")
    parser.add_argument("--max-chars", type=int, default=900, help="发送给 DeepSeek 的最大字符数。")
    parser.add_argument("--sentences", type=int, default=6, help="读取最近几句话。")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    transcript_path = Path(args.transcript)
    latest_question = read_latest_question_context(transcript_path, max_chars=args.max_chars)
    prompt = latest_question or read_recent_transcript(transcript_path, max_chars=args.max_chars, sentence_count=args.sentences)
    if not prompt:
        json_print({"need_hint": False, "reason": "继续听"})
        return
    json_print(call_deepseek(prompt))


if __name__ == "__main__":
    main()
