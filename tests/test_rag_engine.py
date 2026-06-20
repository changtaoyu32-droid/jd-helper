import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from rag_engine import RAGEngine, build_resume_overview  # noqa: E402


class RAGRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        library = Path(self.temp_dir.name) / "profile.json"
        data = {
            "resume": {
                "raw_text": "",
                "chunks": [
                    "徐工产品服务实习，负责客户反馈、业务支持与企业流程梳理。",
                    "机器视觉工程经历，使用 C#、AIDI 和 OpenCV 优化缺陷检测。",
                    "数之赢数据开发实习，使用 Redis 多级缓存支撑高并发查询。",
                    "渔船作业行为识别项目，完成轨迹特征工程与模型融合。",
                ],
            },
            "jd": {"raw_text": "", "chunks": []},
            "company": {"raw_text": "", "chunks": []},
        }
        library.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.engine = RAGEngine(library)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_machine_vision_query_does_not_fall_back_to_first_employer(self) -> None:
        result = self.engine.retrieve("resume", "请介绍机器视觉经历", top_k=1)
        self.assertIn("机器视觉", result[0])

    def test_high_concurrency_query_selects_data_engineering_experience(self) -> None:
        result = self.engine.retrieve("resume", "你做过哪些高并发优化", top_k=1)
        self.assertIn("数之赢", result[0])
        self.assertIn("高并发", result[0])

    def test_product_service_query_selects_xugong(self) -> None:
        result = self.engine.retrieve("resume", "产品服务和企业流程", top_k=1)
        self.assertIn("徐工", result[0])

    def test_resume_overview_keeps_all_employers_and_projects(self) -> None:
        text = "\n".join(self.engine.data["resume"]["chunks"])
        overview = build_resume_overview(text)
        for marker in ("徐工", "机器视觉", "数之赢", "渔船"):
            self.assertIn(marker, overview)


if __name__ == "__main__":
    unittest.main()
