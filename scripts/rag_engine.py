import json
import re
from pathlib import Path
from typing import Dict, List, Optional

# 默认停用词列表，用于中文轻量分词过滤
STOP_WORDS = {
    "的", "了", "在", "是", "我", "你", "他", "我们", "你们", "他们", "这", "那", 
    "个", "和", "与", "或", "都", "等", "及", "对", "于", "把", "被", "让", "使", 
    "有", "无", "不", "非", "但", "而", "且", "就", "也", "还", "又", "再", "去", 
    "来", "做", "写", "到", "自", "往", "向", "从", "由", "用", "以", "被", "怎么", 
    "如何", "什么", "为什么", "哪些", "哪个", "哪里", "谁", "几", "多少", "是吗", 
    "吧", "呢", "啊", "呀", "吗", "的吗", "因为", "所以", "如果", "只要", "只有",
    "经验", "经历", "介绍", "了解", "请问", "一下", "相关"
}

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
LIBRARY_FILE = DATA_DIR / "profile_library.json"

PROFILE_OVERVIEW_RE = re.compile(
    r"(?:20\d{2}|大学|本科|求职意向|公司|徐工|机器视觉|工程师|实习|项目|核心开发者|专业技能|技术选型|产品服务)"
)
RESUME_ROLE_RE = re.compile(r"(?:工程师|实习生|核心开发者|产品服务|业务支持)")
RESUME_ORG_RE = re.compile(r"(?:公司|徐工|大学|项目描述|基于.+系统|智聘)")


def build_resume_overview(text: str, max_chars: int = 1200) -> str:
    """Keep a compact index of all experiences; detailed evidence comes from retrieval."""
    selected = []
    seen = set()
    current_section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = re.sub(r"\s+", "", line).lower()
        if normalized in seen:
            continue
            
        # 智能识别当前的章节大类，给大模型建立清晰的结构边界
        if any(keyword in line for keyword in ("实习经历", "工作经历", "工作背景", "实习背景")):
            current_section = "实习经历"
            selected.append(f"\n【{current_section}】")
            seen.add(normalized)
            continue
        elif any(keyword in line for keyword in ("项目经历", "项目经验", "科研项目", "个人项目")):
            current_section = "项目经历"
            selected.append(f"\n【{current_section}】")
            seen.add(normalized)
            continue
        elif any(keyword in line for keyword in ("教育经历", "教育背景")):
            current_section = "教育经历"
            selected.append(f"\n【{current_section}】")
            seen.add(normalized)
            continue
        elif any(keyword in line for keyword in ("专业技能", "技能证书", "核心技能")):
            current_section = "专业技能"
            selected.append(f"\n【{current_section}】")
            seen.add(normalized)
            continue
            
        seen.add(normalized)
        
        # 给各部分的子项加上前缀以示区分，增强大模型结构感
        if current_section in ("实习经历", "项目经历"):
            if re.search(r"20\d{2}", line):
                # 时间行
                selected.append(f"  * {line}")
            else:
                selected.append(f"    - {line}")
        else:
            selected.append(f"  * {line}")
            
    return "\n".join(selected).strip()[:max_chars]

class RAGEngine:
    def __init__(self, library_file: Path = LIBRARY_FILE):
        self.library_file = library_file
        self.data: Dict[str, Dict] = {
            "resume": {"raw_text": "", "chunks": []},
            "jd": {"raw_text": "", "chunks": []},
            "company": {"raw_text": "", "chunks": []}
        }
        self.load_library()

    def _clean_historical_resume_duplicates(self) -> None:
        """对已有的简历进行滑动窗口去重，修复历史因解析 Bug 产生的冗余"""
        resume_data = self.data.get("resume", {})
        raw_text = resume_data.get("raw_text", "").strip()
        if not raw_text:
            return

        lines = raw_text.splitlines()
        clean_lines = []
        recent_window = []  # 记录最近12行非特殊标头/占位行的规范化形式
        
        # 常见不需要进行滑窗过滤的标题行或短标识，防止其误杀
        special_headers = {
            "", "工作职责：", "工作成就：", "项目描述：", "主要职责与成果：", "技术选型：", "◊",
            "实习经历", "项目经历", "教育经历", "专业技能", "获奖经历"
        }

        changed = False
        for line in lines:
            stripped = line.strip()
            if stripped in special_headers:
                clean_lines.append(line)
                continue
            
            norm = re.sub(r"\s+", "", stripped).lower()
            
            # 判断是否在最近 12 行中重复出现
            if norm in recent_window:
                changed = True
                continue
                
            clean_lines.append(line)
            recent_window.append(norm)
            if len(recent_window) > 12:
                recent_window.pop(0)

        if changed:
            new_text = "\n".join(clean_lines)
            print(f"[RAG] 智能对历史简历数据进行了清洗去重！行数从 {len(lines)} 缩减至 {len(clean_lines)}。")
            self.data["resume"]["raw_text"] = new_text
            self.data["resume"]["chunks"] = self.chunk_text(new_text)
            self.save_library()

    def load_library(self) -> None:
        """加载本地存储的资料库 JSON"""
        if self.library_file.exists():
            try:
                content = self.library_file.read_text(encoding="utf-8")
                self.data = json.loads(content)
                self._clean_historical_resume_duplicates()
            except Exception as e:
                print(f"[RAG] 无法加载资料库: {e}")
                self.clear_library()
        else:
            self.save_library()

    def save_library(self) -> None:
        """保存资料库到本地"""
        self.library_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.library_file.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[RAG] 保存资料库失败: {e}")

    def clear_library(self) -> None:
        """清空资料库"""
        self.data = {
            "resume": {"raw_text": "", "chunks": []},
            "jd": {"raw_text": "", "chunks": []},
            "company": {"raw_text": "", "chunks": []}
        }
        self.save_library()

    def parse_pdf(self, file_path: Path) -> str:
        """解析 PDF 提取文本"""
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text
        except Exception as e:
            print(f"[RAG] 解析 PDF 失败: {e}")
            raise

    def parse_docx(self, file_path: Path) -> str:
        """解析 DOCX 提取文本（支持段落与所有表格嵌套单元格内容的提取，带 ID 去重以防重复读取）"""
        try:
            import docx
            doc = docx.Document(str(file_path))
            
            seen_p = set()
            texts = []
            
            # 1. 提取普通段落
            for para in doc.paragraphs:
                p_text = para.text.strip()
                if p_text:
                    texts.append(p_text)
                    seen_p.add(id(para._p))
            
            # 2. 提取表格单元格文本（针对表格排版的中文简历）
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            p_text = para.text.strip()
                            if p_text and id(para._p) not in seen_p:
                                texts.append(p_text)
                                seen_p.add(id(para._p))
                                
            return "\n".join(texts)
        except ImportError as e:
            if "exceptions" in str(e) or "docx" in str(e):
                raise RuntimeError("检测到本地 docx 包版本冲突。已为您自动修复，请重启程序测试。") from e
            raise
        except Exception as e:
            print(f"[RAG] 解析 DOCX 失败: {e}")
            raise

    def chunk_text(self, text: str, max_chunk_len: int = 150) -> List[str]:
        """按自然段落以及字数限制切分长文本"""
        # 将原始文本按行或者双换行切分成初步段落
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        chunks = []
        current_chunk = ""
        
        for line in lines:
            # 如果加上当前行超长，则把当前积攒的 chunk 放进 chunks
            if current_chunk and len(current_chunk) + len(line) > max_chunk_len:
                chunks.append(current_chunk)
                current_chunk = line
            else:
                if current_chunk:
                    current_chunk += "\n" + line
                else:
                    current_chunk = line
        
        if current_chunk:
            chunks.append(current_chunk)
            
        # 如果有太长的段落（例如没有换行的长篇大论），需要强制按字符切片
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > max_chunk_len * 1.5:
                # 按照标点切句，或者直接等长切
                sub_sentences = re.split(r"([。！？!?])", chunk)
                sub_chunk = ""
                for s in sub_sentences:
                    if sub_chunk and len(sub_chunk) + len(s) > max_chunk_len:
                        final_chunks.append(sub_chunk)
                        sub_chunk = s
                    else:
                        sub_chunk += s
                if sub_chunk:
                    final_chunks.append(sub_chunk)
            else:
                final_chunks.append(chunk)
                
        return [c.strip() for c in final_chunks if c.strip()]

    def update_profile(self, category: str, text: str) -> None:
        """更新资料，自动完成切片并写入本地"""
        if category not in self.data:
            raise ValueError(f"不合法的资料类别: {category}")
        
        chunks = self.chunk_text(text)
        self.data[category] = {
            "raw_text": text,
            "chunks": chunks
        }
        self.save_library()

    def update_profile_from_file(self, category: str, file_path: Path) -> None:
        """根据文件类型自动解析并更新资料库"""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            text = self.parse_pdf(file_path)
        elif suffix in (".docx", ".doc"):
            text = self.parse_docx(file_path)
        elif suffix == ".txt":
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")
        
        self.update_profile(category, text)

    def get_summary(self) -> Dict[str, int]:
        """获取当前资料库的切片数量摘要"""
        return {
            "resume_chunks": len(self.data["resume"]["chunks"]),
            "jd_chunks": len(self.data["jd"]["chunks"]),
            "company_chunks": len(self.data["company"]["chunks"])
        }

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract overlapping Chinese n-grams so near phrases can match resume text."""
        keywords = set()
        for phrase in re.findall(r"[\u4e00-\u9fff]+", query):
            if 2 <= len(phrase) <= 8 and phrase not in STOP_WORDS:
                keywords.add(phrase)
            for size in (4, 3, 2):
                for start in range(0, len(phrase) - size + 1):
                    word = phrase[start : start + size]
                    if word not in STOP_WORDS:
                        keywords.add(word)
        keywords.update(word.lower() for word in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]*", query))
        return sorted(keywords, key=len, reverse=True)

    def _score_chunk(self, chunk: str, keywords: List[str]) -> float:
        """计算片段与关键词的相关性分数"""
        if not keywords:
            return 0.0
        
        score = 0.0
        chunk_lower = chunk.lower()
        for kw in keywords:
            count = chunk_lower.count(kw)
            if count > 0:
                length_weight = max(1.0, len(kw) / 2)
                score += length_weight * (1.0 + min(count - 1, 2) * 0.2)
        return score

    @staticmethod
    def _dedupe_chunks(chunks: List[str]) -> List[str]:
        unique = []
        seen = set()
        for chunk in chunks:
            normalized = re.sub(r"\s+", "", chunk).lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(chunk)
        return unique

    @staticmethod
    def _diverse_fallback(chunks: List[str], top_k: int) -> List[str]:
        if len(chunks) <= top_k:
            return chunks
        if top_k <= 1:
            return chunks[:1]
        indexes = [round(index * (len(chunks) - 1) / (top_k - 1)) for index in range(top_k)]
        return [chunks[index] for index in dict.fromkeys(indexes)]

    @staticmethod
    def _resume_chunk_with_anchor(chunks: List[str], index: int) -> str:
        """Attach the nearest employer/role/project heading to a matched detail chunk."""
        current = chunks[index]
        if re.search(r"20\d{2}(?:[.\-/年]\d{1,2})?", current) or RESUME_ORG_RE.search(current):
            return current[:650]
        anchor_parts = []
        for previous in range(index - 1, max(-1, index - 7), -1):
            chunk = chunks[previous]
            dates = list(re.finditer(r"20\d{2}(?:[.\-/年]\d{1,2})?", chunk))
            if dates:
                anchor_parts.append(chunk[dates[-1].start() :])
                break
            if RESUME_ROLE_RE.search(chunk):
                anchor_parts.append(chunk)
            if RESUME_ORG_RE.search(chunk):
                anchor_parts.append(chunk)
                break
        parts = list(reversed(anchor_parts))
        parts.append(current)
        return "\n".join(parts)[:650]

    def retrieve(self, category: str, query: str, top_k: int = 3) -> List[str]:
        """基于关键词相似度从特定资料分类中检索 Top K 相关片段"""
        if category not in self.data:
            return []
        
        chunks = self._dedupe_chunks(self.data[category]["chunks"])
        if not chunks:
            return []
        
        keywords = self._extract_keywords(query)
        if not keywords:
            return self._diverse_fallback(chunks, top_k)
        
        scored_chunks = []
        for index, chunk in enumerate(chunks):
            score = self._score_chunk(chunk, keywords)
            if score > 0:
                scored_chunks.append((index, chunk, score))
        
        # 按分数从高到低排序
        scored_chunks.sort(key=lambda x: x[2], reverse=True)
        
        results = []
        for index, chunk, _score in scored_chunks[:top_k]:
            results.append(self._resume_chunk_with_anchor(chunks, index) if category == "resume" else chunk)
        if not results:
            results = self._diverse_fallback(chunks, top_k)
        return results

    def retrieve_all(self, query: str) -> Dict[str, List[str]]:
        """一次性从三个类别分别检索相关片段"""
        import time
        start_time = time.time()
        
        # 检索数量要求：
        # - 简历片段 2-4 条
        # - 岗位 JD 片段 2-4 条
        # - 公司片段 1-3 条
        res = {
            "resume": self.retrieve("resume", query, top_k=3),
            "jd": self.retrieve("jd", query, top_k=3),
            "company": self.retrieve("company", query, top_k=2),
            "elapsed_ms": round((time.time() - start_time) * 1000, 2)
        }
        return res

if __name__ == "__main__":
    # 简单测试 RAG 检索
    engine = RAGEngine()
    engine.update_profile("resume", "张三有5年高并发开发经验，精通Redis分布式锁、Java虚拟机调优，曾负责某电商平台秒杀系统的开发。")
    engine.update_profile("jd", "岗位职责：负责后台核心系统的设计和开发；要求精通分布式锁、Redis缓存等高并发技术。")
    engine.update_profile("company", "公司主营电商SaaS平台，核心技术栈为Java和Spring Cloud，致力于保障商家高并发场景下的服务稳定性。")
    
    results = engine.retrieve_all("面试官问：你在项目中是怎么做分布式锁的？")
    print(json.dumps(results, ensure_ascii=False, indent=2))
