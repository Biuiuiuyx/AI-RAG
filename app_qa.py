import streamlit as st
import time
import json
import os
import glob

from rag import RagService
import config_data as config

# 侧边栏导航
st.sidebar.title("导航")
page = st.sidebar.radio("选择页面", ["智能客服", "RAG评估"])

if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

if page == "智能客服":
    st.title("智能客服")
    st.divider()

    if "message" not in st.session_state:
        st.session_state["message"] = [{"role": "assistant", "content": "你好，需要什么帮助？"}]

    for msg in st.session_state["message"]:
        st.chat_message(msg["role"]).write(msg["content"])

    prompt = st.chat_input()
    if prompt:
        st.chat_message("user").write(prompt)
        st.session_state["message"].append({"role": "user", "content": prompt})

        ai_res_list = []
        with st.spinner("思考中..."):
            res_stream = st.session_state["rag"].chain.stream({"input": prompt}, config.session_config)

            def capture(generator, res_list):
                for chunk in generator:
                    res_list.append(chunk)
                    yield chunk

            st.chat_message("assistant").write_stream(capture(res_stream, ai_res_list))
            st.session_state["message"].append({"role":"assistant", "content": "".join(ai_res_list)})

elif page == "RAG评估":
    st.title("RAG 系统评估")
    st.divider()
    st.markdown("使用 ragas 库对 RAG 系统进行多维度量化评估，支持 A/B 对比。")

    # 评估模式选择
    eval_mode = st.selectbox(
        "评估模式",
        ["运行评估", "对比结果", "查看历史结果"]
    )

    if eval_mode == "运行评估":
        st.subheader("运行评估")

        # 选择数据集
        dataset_options = ["eval_dataset_ragas.json"]
        if os.path.exists("eval_dataset_ragas_auto.json"):
            dataset_options.append("eval_dataset_ragas_auto.json")

        # 也允许上传自定义数据集
        uploaded_file = st.file_uploader("上传自定义数据集 (JSON)", type=["json"])
        if uploaded_file is not None:
            import tempfile

            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
                f.write(uploaded_file.getvalue().decode("utf-8"))
                temp_path = f.name
            dataset_options.insert(0, temp_path)

        dataset_path = st.selectbox("选择测试数据集", dataset_options)

        # 选择指标
        all_metrics = [
            "context_recall", "context_precision", "context_entity_recall",
            "faithfulness", "answer_relevance", "answer_correctness",
            "answer_semantic_similarity"
        ]
        selected_metrics = st.multiselect(
            "评估指标 (空选则使用全部)",
            all_metrics,
            default=[]
        )

        if st.button("开始评估", type="primary"):
            from ragas_eval import RagasEvaluator
            from ragas.metrics import (
                ContextRecall, ContextPrecision, ContextEntityRecall,
                Faithfulness, AnswerRelevance, AnswerCorrectness, AnswerSemanticSimilarity,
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

            if selected_metrics:
                metrics = [metric_map[m] for m in selected_metrics]
                evaluator = RagasEvaluator(metrics=metrics)
            else:
                evaluator = RagasEvaluator()

            with st.spinner("正在评估，请稍候..."):
                try:
                    result = evaluator.evaluate(dataset_path)
                    st.success("评估完成！")

                    # 显示结果
                    st.subheader("评估结果")
                    st.write(f"评估时间: {result['timestamp']}")
                    st.write(f"样本数量: {result['total_samples']}")

                    # 显示平均分
                    scores = result.get("scores", [])
                    metrics_used = result.get("metrics_used", [])
                    if scores and metrics_used:
                        st.write("### 各指标平均得分")
                        for metric in metrics_used:
                            values = [s.get(metric) for s in scores if metric in s and s[metric] is not None]
                            if values:
                                avg = sum(values) / len(values)
                                st.write(f"- **{metric}**: {avg:.4f}")

                    # 显示详细表格
                    st.write("### 详细得分")
                    import pandas as pd
                    df = pd.DataFrame(scores)
                    st.dataframe(df, use_container_width=True)

                except Exception as e:
                    st.error(f"评估失败: {e}")

    elif eval_mode == "对比结果":
        st.subheader("A/B 对比")

        # 获取历史评估结果
        eval_files = glob.glob("eval_results/ragas_eval_*.json")
        eval_files.sort()

        if len(eval_files) < 2:
            st.warning("至少需要两个评估结果文件才能进行对比。请先运行至少两次评估。")
        else:
            col1, col2 = st.columns(2)
            with col1:
                baseline_path = st.selectbox("选择基线结果", eval_files, index=0)
            with col2:
                current_path = st.selectbox("选择当前结果", eval_files, index=len(eval_files)-1)

            if st.button("开始对比", type="primary"):
                from ragas_eval import compare_two_evaluations

                try:
                    report_path = compare_two_evaluations(current_path, baseline_path)

                    if os.path.exists(report_path):
                        with open(report_path, "r", encoding="utf-8") as f:
                            report_content = f.read()
                        st.markdown(report_content)

                except Exception as e:
                    st.error(f"对比失败: {e}")

    elif eval_mode == "查看历史结果":
        st.subheader("历史评估结果")

        eval_files = glob.glob("eval_results/ragas_eval_*.json")
        eval_files.sort(reverse=True)

        if not eval_files:
            st.info("暂无评估结果，请先运行评估。")
        else:
            selected_file = st.selectbox("选择结果文件", eval_files)

            if selected_file:
                with open(selected_file, "r", encoding="utf-8") as f:
                    result = json.load(f)

                st.write(f"评估时间: {result['timestamp']}")
                st.write(f"样本数量: {result['total_samples']}")

                # 显示详细得分
                if result.get("scores"):
                    import pandas as pd
                    df = pd.DataFrame(result["scores"])
                    st.dataframe(df, use_container_width=True)

                    # 显示平均分
                    st.write("### 平均得分")
                    metrics = result.get("metrics_used", [])
                    for metric in metrics:
                        values = [s.get(metric) for s in result["scores"] if metric in s and s[metric] is not None]
                        if values:
                            avg = sum(values) / len(values)
                            st.write(f"- **{metric}**: {avg:.4f}")