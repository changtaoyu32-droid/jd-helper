# 🔵 实时面试训练与复盘助手 (Real-time Interview Assistant)

这是一个将 **豆包流式 ASR 2.0 语音识别**、**本地轻量级 RAG 简历资料库** 与 **DeepSeek 大模型极速流式推理** 深度融合的智能化桌面面试辅助系统。

系统能够实时捕捉麦克风/系统内录声音，进行高准确度毫秒级语音转文字，并结合您的**个人简历**、**岗位 JD** 及**公司背景**片段进行本地检索，在大模型收到提问后以 **数百毫秒级首包延迟 (TTFT)** 进行 6 维技术卡片的流式分发打字，帮助求职者在模拟面试、口语对练、以及会后复盘中提供坚实的技术支撑与表现分析。

---

## ✨ 核心功能亮点

### 🎨 莫兰迪高保真奶油风 UI
* **聊天气泡对话流**：左侧转录区升级为极富聊天软件质感的对话流，自动将 ASR 成句识别并打上 `面试官`（宝蓝）与 `候选人`（深绿）头像胶囊及时间戳。支持根据窗口拉伸**自适应宽度动态换行**。
* **6 维 Accent 彩条卡片组**：右侧 AI 提示卡改造为 6 个带有高反差彩色边缘及 Unicode 图标的独立卡片（可以直接说的回答、我的相关经历、公司如何应用、回答思路、可能追问、避坑提醒）。
* **多头同步流式打字**：独创大模型流式切片分发算法，随着 LLM 的吐字，6 个卡片能**独立同步呈现打字机输出效果**，交互动感十足。
* **日夜间模式无缝切换**：所有配色均采用双色元组自适应，支持一键切换“明亮奶油风”与“暗色普鲁士蓝”，彻底规避融色和白底白字问题。

### ⚡ 大模型推理优化
* **连接池 Keep-Alive 复用**：全局复用单个 OpenAI API 客户端，免除了每次大模型请求重复进行 TCP 握手和 TLS 协商所造成的 600ms+ 建连开销。
* **连接热身预热 (Warmup)**：软件冷启动后在后台自动发起 1 Token 哑请求，提前打通网络通道，确保**首个真实提问**立刻获得极速响应。
* **均衡简历 RAG**：保留徐工、机器视觉、数之赢、渔船识别与智聘等完整经历总览，再按当前问题动态检索最相关片段，避免固定套用某一家公司的案例。
* **低延迟模型链路**：默认使用同渠道实测首包更快的 `Qwen/Qwen2.5-14B-Instruct`，并限制提示卡输出长度；模型与地址仍可通过环境变量替换。

### 🎙 智能语音识别与控制
* **录音一键 Toggle**：工具栏双键合一，绿底 `开始录音` 点击后一键转换为红底 `停止录音`。解除主线程 ASR Thread 的同步 `join` 阻塞，实现零等待瞬间切换。
* **慢速语音成句与二遍识别**：使用优化双向流的 `definite` 二遍结果作为最终成句，默认等待 1.2 秒静音再判停，并继续合并不完整问题片段；判停时间可用 `DOUBAO_END_WINDOW_MS` 调整。
* **口音与专业词增强**：开启语种/方言检测、语义顺滑与非流式二遍识别，并通过 `DOUBAO_HOTWORDS` 注入岗位、公司和项目中的易错词。
* **连续问题排队**：完整问题按 FIFO 顺序生成答案，不再把最近两句盲目拼接，也不会用新问题强制覆盖仍在生成的上一问。
* **全链路性能打点**：构建了毫秒级追踪工具 `PerfLogger`，在状态栏实时显示 **STT 识别、RAG 检索、LLM 首字、LLM 完整、UI 刷新**的全部生命周期耗时，时延白盒化。
* **一键面试复盘**：会后一键整理去重转录文件，并结合大模型自动生成面试全局深度复盘报告 `review.md`。

---

## 🚀 快速开始

### 1. 环境准备
确保您的系统安装了 Python 3.10+，并安装项目所需的音视频及大模型库：

```powershell
pip install -r requirements.txt
```

### 2. 配置环境变量
复制根目录下的配置示例文件：

```powershell
Copy-Item .env.example .env
```

使用编辑器打开 `.env` 文件并填写相关密钥（不要提交 `.env` 至 Git 仓库）：

```env
# 1. 豆包流式 ASR 2.0 配置
DOUBAO_API_KEY=您的火山引擎ASR密钥
DOUBAO_APP_KEY=
DOUBAO_ACCESS_KEY=
DOUBAO_RESOURCE_ID=volc.seedasr.sauc.duration
DOUBAO_WS_URL=wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async
DOUBAO_ENABLE_SECOND_PASS=true
DOUBAO_ENABLE_LID=true
DOUBAO_END_WINDOW_MS=1200
DOUBAO_HOTWORDS=渔业管理,质量工程师,高并发,项目管理,产品服务

# 2. SiliconFlow 大模型配置（默认选择当前渠道实测首包更快的 Qwen2.5-14B）
DEEPSEEK_BASE_URL=https://api.siliconflow.cn/v1
DEEPSEEK_MODEL=Qwen/Qwen2.5-14B-Instruct
DEEPSEEK_API_KEY=您的硅基流动密钥(sk-...)
```

### 3. 一键运行与控制

* **启动软件**：
  双击根目录下的 `start_assistant.bat` 或是使用 PowerShell 运行：
  ```powershell
  .\start_assistant.ps1
  ```
  *(软件默认会自动检测您的麦克风并开始监听录音)*

* **指定输入音频设备启动**：
  若您戴了耳机或者想用系统内录（捕获对方声音，屏蔽自己），可先查看系统设备列表：
  ```powershell
  .\list_audio_devices.ps1
  ```
  根据输出的设备 ID（例如 12），传入设备 ID 运行：
  ```powershell
  .\start_assistant.ps1 -Device 12
  ```

* **安全停止软件**：
  双击根目录下的 `stop_assistant.bat` 或是运行：
  ```powershell
  .\stop_assistant.ps1
  ```

---

## 📁 目录文件与日志说明

### 核心代码结构
* `scripts/full_assistant.py`：主桌面助手 GUI 程序，包含气泡渲染、 Accent 卡片及大模型流式调用。
* `scripts/rag_engine.py`：本地简历及岗位 RAG 检索器，支持分词过滤、相似度计算与 PDF/Word 解析。
* `scripts/doubao_asr_client.py`：豆包流式 ASR 2.0 客户端通信协议封装。
* `scripts/interview_review.py`：面试结束后生成复盘 Markdown 报告的后台处理器。
* `scripts/transcript_utils.py`：ASR 文本清理、停用词分词、 fragments 自动拼接等工具函数集。

### 归档与分析日志
* `data/profile_library.json`：存储在本地的已解析并切片后的简历、岗位 JD 与公司官网描述数据库。
* `transcript.md`：当前面试会话的实时转录归档（带时间戳）。
* `review.md`：会后一键生成的结构化面试复盘报告。
* `logs/performance.log`：全链路毫秒级性能打点日志（记录 STT/RAG/LLM/UI 的精细开销，供延时排查）。
* `logs/hint_events.log`：提示卡触发事件、模型流式回包及界面渲染的追踪事件日志。
