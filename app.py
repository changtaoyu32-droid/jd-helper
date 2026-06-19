import os
import tempfile
import traceback
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MODEL_CACHE_DIR = BASE_DIR / "models_cache"
UPLOAD_DIR.mkdir(exist_ok=True)
MODEL_CACHE_DIR.mkdir(exist_ok=True)

os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_CACHE_DIR))
os.environ.setdefault("FUNASR_CACHE", str(MODEL_CACHE_DIR))

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".pcm"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

_model = None
_model_error = None


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def get_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error is not None:
        raise RuntimeError(_model_error)

    try:
        from funasr import AutoModel

        _model = AutoModel(
            model="paraformer-zh",
            vad_model="fsmn-vad",
            punc_model="ct-punc",
            device=get_device(),
        )
        return _model
    except Exception as exc:
        _model_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        raise


def extract_text(result) -> str:
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")).strip())
            else:
                parts.append(str(item).strip())
        return "\n".join(part for part in parts if part)
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    return str(result).strip()


def transcribe_audio(audio_path: Path, hotwords: str = ""):
    model = load_model()
    kwargs = {
        "input": str(audio_path),
        "batch_size_s": 300,
    }
    if hotwords.strip():
        kwargs["hotword"] = hotwords.strip()
    result = model.generate(**kwargs)
    return extract_text(result), result


HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>本地语音识别系统</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #1f2937;
      --muted: #65758b;
      --line: #dbe3ef;
      --accent: #0f766e;
      --accent-strong: #0b5f59;
      --danger: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .shell {
      max-width: 1100px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }
    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 22px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 30px;
      letter-spacing: 0;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 15px;
    }
    .status {
      padding: 10px 14px;
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      color: var(--muted);
      min-width: 180px;
      text-align: center;
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 430px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 20px;
    }
    label {
      display: block;
      font-weight: 700;
      margin-bottom: 8px;
    }
    input[type="file"], textarea {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--text);
      padding: 11px 12px;
      font: inherit;
    }
    textarea {
      min-height: 90px;
      resize: vertical;
    }
    .hint {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.7;
      margin: 8px 0 18px;
    }
    button {
      width: 100%;
      height: 44px;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      font-size: 16px;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { background: var(--accent-strong); }
    button:disabled {
      opacity: .55;
      cursor: wait;
    }
    .result {
      min-height: 330px;
      white-space: pre-wrap;
      line-height: 1.8;
      font-size: 17px;
    }
    .error {
      color: var(--danger);
      white-space: pre-wrap;
      line-height: 1.7;
    }
    .meta {
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
      line-height: 1.8;
    }
    @media (max-width: 860px) {
      header { display: block; }
      .status { margin-top: 16px; text-align: left; }
      .layout { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <h1>本地语音识别系统</h1>
        <p class="subtitle">FunASR 免费本地识别，上传音频后转写为中文文本。</p>
      </div>
      <div class="status" id="status">检查模型状态中...</div>
    </header>

    <section class="layout">
      <form class="panel" id="form">
        <label for="audio">音频文件</label>
        <input id="audio" name="audio" type="file" accept=".wav,.mp3,.m4a,.flac,.ogg,.pcm,audio/*" required>
        <p class="hint">推荐 wav：16kHz、16bit、单声道。mp3/m4a 如果失败，先用 ffmpeg 转成 wav。</p>

        <label for="hotwords">热词，可不填</label>
        <textarea id="hotwords" name="hotwords" placeholder="例如：船舶 卫士 轨迹 围网 拖网"></textarea>
        <p class="hint">第一次识别会下载模型，可能需要几分钟；下载完成后会明显变快。</p>

        <button id="submit" type="submit">开始识别</button>
      </form>

      <section class="panel">
        <label>识别结果</label>
        <div class="result" id="result">等待上传音频...</div>
        <div class="meta" id="meta">模型：paraformer-zh + fsmn-vad + ct-punc</div>
      </section>
    </section>
  </main>

  <script>
    const statusEl = document.getElementById("status");
    const form = document.getElementById("form");
    const submit = document.getElementById("submit");
    const resultEl = document.getElementById("result");
    const metaEl = document.getElementById("meta");

    async function refreshStatus() {
      try {
        const res = await fetch("/api/status");
        const data = await res.json();
        statusEl.textContent = data.ready ? `模型已加载 · ${data.device}` : `模型未加载 · ${data.device}`;
      } catch {
        statusEl.textContent = "服务状态未知";
      }
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const file = document.getElementById("audio").files[0];
      if (!file) return;

      submit.disabled = true;
      submit.textContent = "识别中...";
      resultEl.className = "result";
      resultEl.textContent = "正在加载模型并识别，请稍等。第一次运行会比较慢。";
      metaEl.textContent = `文件：${file.name}`;

      const body = new FormData(form);
      const start = performance.now();
      try {
        const res = await fetch("/api/transcribe", { method: "POST", body });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          throw new Error(data.error || "识别失败");
        }
        resultEl.textContent = data.text || "没有识别到文本。";
        metaEl.textContent = `耗时：${data.elapsed_seconds}s · 文件：${data.filename}`;
      } catch (error) {
        resultEl.className = "error";
        resultEl.textContent = error.message;
        metaEl.textContent = `请求耗时：${((performance.now() - start) / 1000).toFixed(2)}s`;
      } finally {
        submit.disabled = false;
        submit.textContent = "开始识别";
        refreshStatus();
      }
    });

    refreshStatus();
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(HTML)


@app.get("/api/status")
def status():
    return jsonify(
        {
            "ready": _model is not None,
            "device": get_device(),
            "model_error": _model_error,
            "cache_dir": str(MODEL_CACHE_DIR),
        }
    )


@app.post("/api/transcribe")
def transcribe():
    if "audio" not in request.files:
        return jsonify({"ok": False, "error": "没有收到 audio 文件。"}), 400

    audio = request.files["audio"]
    if not audio.filename:
        return jsonify({"ok": False, "error": "请选择一个音频文件。"}), 400
    if not allowed_file(audio.filename):
        return jsonify({"ok": False, "error": "暂不支持这个文件格式，请上传 wav/mp3/m4a/flac/ogg/pcm。"}), 400

    safe_name = secure_filename(audio.filename) or "audio.wav"
    suffix = Path(safe_name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=UPLOAD_DIR) as tmp:
        temp_path = Path(tmp.name)
        audio.save(tmp)

    try:
        import time

        start = time.time()
        text, raw = transcribe_audio(temp_path, request.form.get("hotwords", ""))
        elapsed = round(time.time() - start, 2)
        return jsonify(
            {
                "ok": True,
                "text": text,
                "raw": raw,
                "filename": safe_name,
                "elapsed_seconds": elapsed,
            }
        )
    except Exception as exc:
        return jsonify(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
            }
        ), 500
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False)
