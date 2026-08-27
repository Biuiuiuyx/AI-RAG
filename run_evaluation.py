"""
RAG 评估执行入口
支持：单次评估、A/B 对比、自动生成数据后评估

用法：
    python run_evaluation.py                    # 使用默认数据集执行评估
    python run_evaluation.py --generate         # 自动生成数据后评估
    python run_evaluation.py --compare base.json curr.json  # A/B 对比
"""
import argparse
import os
import sys

from ragas_eval import RagasEvaluator, compare_two_evaluations
from auto_generate_eval_data import auto_generate_dataset


def print_usage():
    print("""
RAG 评估工具

用法:
    python run_evaluation.py                    使用 eval_dataset_ragas.json 执行评估
    python run_evaluation.py --generate       自动生成数据后执行评估
    python run_evaluation.py --auto           仅自动生成数据（不评估）
    python run_evaluation.py --compare base.json curr.json  对比两个评估结果
    
参数:
    --dataset, -d     指定测试数据集路径 (默认: eval_dataset_ragas.json)
    --output, -o      指定结果输出目录 (默认: ./eval_results)
    --metrics, -m     指定评估指标，逗号分隔 (默认: 全部)
                      可选: context_recall, context_precision, context_entity_recall,
                            faithfulness, answer_relevance, answer_correctness,
                            answer_semantic_similarity
    """)


def main():
    parser = argparse.ArgumentParser(description="RAG 评估工具")
    parser.add_argument("--generate", action="store_true", help="自动生成数据后执行评估")
    parser.add_argument("--auto", dest="auto_only", action="store_true", help="仅自动生成数据（不评估）")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CURRENT"), help="对比两个评估结果文件")
    parser.add_argument("--dataset", "-d", default="eval_dataset_ragas.json", help="测试数据集路径")
    parser.add_argument("--output", "-o", default="./eval_results", help="结果输出目录")
    parser.add_argument("--metrics", "-m", default="", help="指定评估指标，逗号分隔")

    args = parser.parse_args()

    # A/B 对比模式
    if args.compare:
        baseline_path, current_path = args.compare
        print(f"正在对比评估结果...")
        print(f"  基线: {baseline_path}")
        print(f"  当前: {current_path}")
        compare_two_evaluations(current_path, baseline_path)
        return

    # 自动生成数据模式
    if args.generate or args.auto_only:
        from auto_generate_eval_data import auto_generate_dataset

        # 定义测试问题（可扩展）
        test_questions = [
            {"question": "身高175体重150斤，推荐什么尺码？", "ground_truth": "建议XL码。"},
            {"question": "牛仔材质怎么保养？", "ground_truth": "建议反面洗涤，避免暴晒。"},
            {"question": "白色T恤怎么洗不会发黄？", "ground_truth": "使用中性洗涤剂，避免暴晒。"},
            {"question": "羊毛衫缩水了怎么办？", "ground_truth": "可用护发素浸泡后拉伸恢复。"},
        ]

        dataset_path = "eval_dataset_ragas_auto.json"
        print(f"正在自动生成测试数据...")
        auto_generate_dataset(test_questions, dataset_path)

        if args.auto_only:
            print(f"数据已生成: {dataset_path}")
            return

        # 自动生成后继续评估
        args.dataset = dataset_path

    # 检查数据集存在
    if not os.path.exists(args.dataset):
        print(f"错误: 找不到测试数据集 '{args.dataset}'")
        print("请确保数据集存在，或使用 --generate 自动生成")
        sys.exit(1)

    # 构建指标列表
    from ragas.metrics import (
        _ContextRecall as ContextRecall,
        _ContextPrecision as ContextPrecision,
        _ContextEntityRecall as ContextEntityRecall,
        _Faithfulness as Faithfulness,
        _AnswerRelevancy as AnswerRelevance,
        _AnswerCorrectness as AnswerCorrectness,
        _SemanticSimilarity as AnswerSemanticSimilarity,
    )

    metric_map = {
        "context_recall": ContextRecall(),
        "context_precision": ContextPrecision(),
        "context_entity_recall": ContextEntityRecall(),
        "faithfulness": Faithfulness(),
        "answer_relevance": AnswerRelevance(),
        "answer_correctness": AnswerCorrectness(),
        "answer_semantic_similarity": AnswerSemanticSimilarity(),
    }

    if args.metrics:
        metric_names = [m.strip() for m in args.metrics.split(",")]
        metrics = [metric_map[m] for m in metric_names if m in metric_map]
        if not metrics:
            print(f"错误: 无效的指标 '{args.metrics}'")
            sys.exit(1)
        evaluator = RagasEvaluator(metrics=metrics)
    else:
        evaluator = RagasEvaluator()

    # 执行评估
    print(f"开始评估: {args.dataset}")
    print(f"输出目录: {args.output}")
    result = evaluator.evaluate(args.dataset, args.output)

    print("\n评估完成！")
    print(f"结果已保存至: {args.output}/")


if __name__ == "__main__":
    main()
