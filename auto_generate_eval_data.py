"""
自动从当前 RAG 系统生成测试数据集
只需要提供问题列表和标准答案，自动生成 ragas 格式的评估数据
"""
import json
import os
from typing import List, Dict

from rag import RagService
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config


def auto_generate_dataset(
    test_cases: List[Dict[str, str]],
    output_path: str = "eval_dataset_ragas_auto.json"
) -> List[Dict]:
    """
    自动运行 RAG 系统，生成 ragas 格式测试数据

    :param test_cases: 问题列表，每项需包含 question 和 ground_truth
        示例：
        [
            {"question": "身高175体重150斤推荐什么尺码？", "ground_truth": "建议XL码。"},
        ]
    :param output_path: 输出文件路径
    :return: 生成的 ragas 格式数据集
    """
    print("正在初始化 RAG 服务...")
    rag = RagService()

    print("正在初始化向量检索服务...")
    vector_service = VectorStoreService(
        embedding=DashScopeEmbeddings(model=config.embedding_model),
    )
    retriever = vector_service.get_retriever()

    dataset = []
    total = len(test_cases)

    for idx, item in enumerate(test_cases, 1):
        question = item["question"]
        ground_truth = item["ground_truth"]

        print(f"\n[{idx}/{total}] 正在处理: {question}")

        # 获取回答
        try:
            answer = rag.chain.invoke(
                {"input": question},
                config.session_config
            )
            print(f"  回答: {answer[:80]}...")
        except Exception as e:
            print(f"  获取回答失败: {e}")
            answer = ""

        # 获取检索上下文
        try:
            docs = retriever.invoke(question)
            contexts = [doc.page_content for doc in docs[:5]]
            print(f"  检索到 {len(contexts)} 个上下文片段")
        except Exception as e:
            print(f"  检索失败: {e}")
            contexts = []

        dataset.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
        })

    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"\n数据已保存: {output_path}")
    print(f"共处理 {len(dataset)} 条数据")
    return dataset


def auto_generate_from_json(input_path: str, output_path: str = None):
    """
    从 JSON 文件读取问题列表，自动生成测试数据

    输入文件格式：
    [
        {"question": "...", "ground_truth": "..."},
    ]
    """
    with open(input_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_generated{ext}"

    return auto_generate_dataset(test_cases, output_path)


if __name__ == "__main__":
    # 方式 1：直接在代码中定义问题
    test_questions = [
        {
            "question": "身高175体重150斤，推荐什么尺码？",
            "ground_truth": "根据尺码表，身高175cm、体重150斤建议选择XL码。"
        },
        {
            "question": "牛仔材质怎么保养？",
            "ground_truth": "牛仔材质建议反面洗涤，避免阳光直射暴晒，减少洗涤频率以保持色泽。"
        },
        {
            "question": "白色T恤怎么洗不会发黄？",
            "ground_truth": "白色T恤建议使用中性洗涤剂，避免使用含漂白剂的洗衣粉，洗后避免暴晒。"
        },
        {
            "question": "羊毛衫缩水了怎么办？",
            "ground_truth": "羊毛衫缩水后可尝试用护发素浸泡后轻轻拉伸恢复，或使用蒸汽熨斗加热后整形。"
        },
    ]

    auto_generate_dataset(test_questions)
