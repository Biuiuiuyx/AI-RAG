"""
RAGAS 评估核心模块
集成到当前 AI-RAG 项目，支持多维度量化评估与 A/B 对比
"""
import json
import os
import csv
from datetime import datetime
from typing import List, Dict, Any, Optional

from datasets import Dataset
from ragas import evaluate as ragas_evaluate
from ragas.metrics import (
    _ContextRecall as ContextRecall,
    _ContextPrecision as ContextPrecision,
    _ContextEntityRecall as ContextEntityRecall,
    _Faithfulness as Faithfulness,
    _AnswerRelevancy as AnswerRelevance,
    _AnswerCorrectness as AnswerCorrectness,
    _SemanticSimilarity as AnswerSemanticSimilarity,
)

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI
import config_data as config


class RagasEvaluator:
    """
    ragas 评估器封装：支持检索质量、生成质量、端到端评估及 A/B 对比
    """

    # 默认评估指标（可按需增减）
    DEFAULT_METRICS = [
        ContextRecall(),
        ContextPrecision(),
        ContextEntityRecall(),
        Faithfulness(),
        AnswerRelevance(),
        AnswerCorrectness(),
        AnswerSemanticSimilarity(),
    ]

    def __init__(self, metrics: Optional[List] = None):
        """
        :param metrics: 自定义评估指标列表，不传则使用默认指标
        """
        self.metrics = metrics or self.DEFAULT_METRICS
        self.embedding = DashScopeEmbeddings(model=config.embedding_model)
        # 创建评估专用 LLM（关闭流式，提高稳定性）
        self.llm = ChatOpenAI(
            model=config.chat_model,
            base_url=config.base_url,
            streaming=False,
        )

    def load_dataset(self, dataset_path: str) -> Dataset:
        """
        加载 ragas 格式的测试数据集并转换为 Dataset

        数据格式要求：
        [
            {
                "question": "...",
                "answer": "...",
                "contexts": [...],
                "ground_truth": "..."
            }
        ]
        """
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for item in raw_data:
            data["question"].append(item["question"])
            data["answer"].append(item.get("answer", ""))
            data["contexts"].append(item.get("contexts", []))
            data["ground_truth"].append(item.get("ground_truth", ""))

        return Dataset.from_dict(data)

    def evaluate(self, dataset_path: str, output_dir: str = "./eval_results") -> Dict[str, Any]:
        """
        执行 ragas 评估并保存结果

        :param dataset_path: 测试数据集路径
        :param output_dir: 结果保存目录
        :return: 评估结果字典
        """
        print(f"正在加载测试数据: {dataset_path}")
        dataset = self.load_dataset(dataset_path)

        print(f"开始评估（指标数: {len(self.metrics)}）...")
        result = ragas_evaluate(
            dataset=dataset,
            metrics=self.metrics,
            llm=self.llm,
            embeddings=self.embedding,
        )

        # ragas 返回 pandas DataFrame
        scores_df = result.to_pandas()
        scores = scores_df.to_dict("records")

        eval_result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_path": dataset_path,
            "metrics_used": [m.name for m in self.metrics],
            "total_samples": len(dataset),
            "scores": scores,
        }

        # 保存结果
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = os.path.join(output_dir, f"ragas_eval_{timestamp}.json")

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(eval_result, f, ensure_ascii=False, indent=2)

        # 保存 CSV 便于查看
        csv_path = os.path.join(output_dir, f"ragas_eval_{timestamp}.csv")
        scores_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        self._print_summary(eval_result, result_path, csv_path)
        return eval_result

    def _print_summary(self, result: Dict[str, Any], result_path: str, csv_path: str):
        """打印评估摘要"""
        print("\n" + "=" * 60)
        print("ragas 评估结果摘要")
        print("=" * 60)
        print(f"评估时间: {result['timestamp']}")
        print(f"样本数量: {result['total_samples']}")
        print(f"使用指标: {', '.join(result['metrics_used'])}")
        print(f"结果文件: {result_path}")
        print(f"CSV 文件: {csv_path}")
        print("\n各指标平均得分:")

        # 计算平均分（排除 None）
        scores = result.get("scores", [])
        metrics = result.get("metrics_used", [])
        for metric in metrics:
            values = [s.get(metric) for s in scores if metric in s and s[metric] is not None]
            if values:
                avg = sum(values) / len(values)
                print(f"  {metric:25s}: {avg:.4f}")

        print("=" * 60)

    @staticmethod
    def compare_with_baseline(current_result: Dict[str, Any], baseline_path: str) -> Dict[str, Any]:
        """将当前结果与基线对比"""
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)

        current_avg = RagasEvaluator._extract_average_scores(current_result)
        baseline_avg = RagasEvaluator._extract_average_scores(baseline)

        comparison = {}
        all_metrics = set(current_avg.keys()) | set(baseline_avg.keys())

        for metric in all_metrics:
            c_val = current_avg.get(metric, 0)
            b_val = baseline_avg.get(metric, 0)
            improvement = c_val - b_val
            improvement_pct = (improvement / b_val * 100) if b_val != 0 else 0

            comparison[metric] = {
                "baseline": b_val,
                "current": c_val,
                "improvement": improvement,
                "improvement_pct": improvement_pct,
            }

        return {
            "baseline_timestamp": baseline.get("timestamp"),
            "current_timestamp": current_result.get("timestamp"),
            "comparison": comparison,
        }

    @staticmethod
    def _extract_average_scores(result: Dict[str, Any]) -> Dict[str, float]:
        """从结果中提取平均分数"""
        scores = result.get("scores", [])
        metrics = result.get("metrics_used", [])

        averages = {}
        for metric in metrics:
            values = [s.get(metric) for s in scores if metric in s and s[metric] is not None]
            if values:
                averages[metric] = sum(values) / len(values)
        return averages


# ========== 报告生成工具 ==========

def generate_comparison_report(comparison: Dict[str, Any], output_path: str):
    """生成 Markdown 对比报告"""
    lines = []
    lines.append("# RAG 系统评估对比报告\n")
    lines.append(f"**基线时间**: {comparison.get('baseline_timestamp', 'N/A')}\n")
    lines.append(f"**当前时间**: {comparison.get('current_timestamp', 'N/A')}\n")
    lines.append("\n## 指标对比\n")
    lines.append("| 指标 | 基线分数 | 当前分数 | 提升值 | 提升幅度 |")
    lines.append("|------|----------|----------|--------|----------|")

    for metric, data in comparison["comparison"].items():
        lines.append(
            f"| {metric} | {data['baseline']:.4f} | {data['current']:.4f} | "
            f"{data['improvement']:+.4f} | {data['improvement_pct']:+.1f}% |"
        )

    lines.append("\n")
    lines.append("## 结论\n")

    improvements = [d["improvement"] for d in comparison["comparison"].values()]
    avg_improvement = sum(improvements) / len(improvements) if improvements else 0

    if avg_improvement > 0:
        lines.append(f"整体提升：平均提升 {avg_improvement:.4f} 分")
    elif avg_improvement < 0:
        lines.append(f"整体下降：平均下降 {abs(avg_improvement):.4f} 分")
    else:
        lines.append("基本持平：与基线相比无明显变化")

    report_text = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"对比报告已保存: {output_path}")
    return report_text


def run_quick_eval(dataset_path: str = "eval_dataset_ragas.json"):
    """快速运行一次评估"""
    evaluator = RagasEvaluator()
    return evaluator.evaluate(dataset_path)


def compare_two_evaluations(current_path: str, baseline_path: str):
    """对比两个评估结果文件并生成报告"""
    evaluator = RagasEvaluator()

    with open(current_path, "r", encoding="utf-8") as f:
        current = json.load(f)

    comparison = RagasEvaluator.compare_with_baseline(current, baseline_path)
    report_path = current_path.replace(".json", "_comparison.md")
    return generate_comparison_report(comparison, report_path)


if __name__ == "__main__":
    # 快速评估示例
    result = run_quick_eval("eval_dataset_ragas.json")
