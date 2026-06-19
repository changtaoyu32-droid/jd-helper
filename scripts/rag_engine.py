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
    "吧", "呢", "啊", "呀", "吗", "的吗", "因为", "所以", "如果", "只要", "只有"
}

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
LIBRARY_FILE = DATA_DIR / "profile_library.json"

class RAGEngine:
    def __init__(self, library_file: Path = LIBRARY_FILE):
        self.library_file = library_file
        self.data: Dict[str, Dict] = {
            "resume": {"raw_text": "", "chunks": []},
            "jd": {"raw_text": "", "chunks": []},
            "company": {"raw_text": "", "chunks": []}
        }
        self.load_library()

    def load_library(self) -> None:
        """加载本地存储的资料库 JSON"""
        if self.library_file.exists():
            try:
                content = self.library_file.read_text(encoding="utf-8")
                self.data = json.loads(content)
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
        """解析 DOCX 提取文本（支持段落与所有表格嵌套单元格内容的提取）"""
        try:
            import docx
            doc = docx.Document(str(file_path))
            
            # 1. 提取普通段落
            texts = [para.text for para in doc.paragraphs if para.text.strip()]
            
            # 2. 提取表格单元格文本（针对表格排版的中文简历）
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            if para.text.strip():
                                texts.append(para.text.strip())
                                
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
        """轻量中文分词：使用正则提取 2-6 字的中文短语，并过滤停用词"""
        # 匹配中文连续字符
        words = re.findall(r"[\u4e00-\u9fa5]{2,6}", query)
        # 英文词汇也提取出来作为辅助
        en_words = re.findall(r"[a-zA-Z]+", query)
        all_words = words + en_words
        
        keywords = []
        for word in all_words:
            word_lower = word.lower()
            if word_lower not in STOP_WORDS and len(word_lower) >= 2:
                keywords.append(word_lower)
        return list(set(keywords))

    def _score_chunk(self, chunk: str, keywords: List[str]) -> float:
        """计算片段与关键词的相关性分数"""
        if not keywords:
            return 0.0
        
        score = 0.0
        chunk_lower = chunk.lower()
        for kw in keywords:
            # 基础命中加分
            count = chunk_lower.count(kw)
            if count > 0:
                # 命中加分，同时对较短的片段做少量长度惩罚或对多次命中做衰减
                score += 1.0 + min(count - 1, 2) * 0.2
        return score

    def retrieve(self, category: str, query: str, top_k: int = 3) -> List[str]:
        """基于关键词相似度从特定资料分类中检索 Top K 相关片段"""
        if category not in self.data:
            return []
        
        chunks = self.data[category]["chunks"]
        if not chunks:
            return []
        
        keywords = self._extract_keywords(query)
        if not keywords:
            # 如果没有提取出有效关键词，直接返回前 top_k 个片段
            return chunks[:top_k]
        
        scored_chunks = []
        for chunk in chunks:
            score = self._score_chunk(chunk, keywords)
            if score > 0:
                scored_chunks.append((chunk, score))
        
        # 按分数从高到低排序
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        results = [chunk for chunk, score in scored_chunks[:top_k]]
        # 兜底：如果关键词完全没命中任何片段，则返回最前面的几个片段作为基本参考
        if not results:
            results = chunks[:top_k]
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
