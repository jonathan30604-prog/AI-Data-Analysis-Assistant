import streamlit as st
import pandas as pd
from schema_analyzer import get_schema
from agent import run_agent
from rag_indexer import index_pdf
from rag_retriever import answer_with_rag
import tempfile
import os

st.title("AI Data Analysis Assistant")

# 側邊欄選擇模式
mode = st.sidebar.radio(
    "選擇模式",
    ["📊 CSV 資料分析", "📄 PDF 文件問答（RAG）"]
)

# ═══════════════════════════════
# 模式一：CSV 資料分析
# ═══════════════════════════════
if mode == "📊 CSV 資料分析":
    st.header("CSV 資料分析")
    st.write("上傳一份 CSV 檔案，然後用自然語言問問題！")

    uploaded_file = st.file_uploader("選擇 CSV 檔案", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("資料預覽")
        st.dataframe(df.head())

        schema = get_schema(df)

        st.subheader("Schema 分析")
        cols = st.columns(3)
        for i, (col, info) in enumerate(schema.items()):
            cols[i % 3].metric(col, info['type'])

        st.subheader("問問題")
        question = st.text_input("輸入你的問題（中文或英文都可以）")

        if st.button("分析", key="csv_btn"):
            if question:
                with st.spinner("AI 正在分析中..."):
                    output = run_agent(question, df, schema)

                if output["success"]:
                    st.success(f"完成！(嘗試次數: {output['attempts']})")

                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.subheader("結果")
                        st.write(output["result"])
                    with col2:
                        st.subheader("圖表")
                        st.pyplot(output["figure"])

                    with st.expander("查看 AI 生成的程式碼"):
                        st.code(output["code"], language="python")
                else:
                    st.error(f"分析失敗: {output['error']}")
            else:
                st.warning("請先輸入問題")

# ═══════════════════════════════
# 模式二：PDF 文件問答（RAG）
# ═══════════════════════════════
elif mode == "📄 PDF 文件問答（RAG）":
    st.header("PDF 文件問答")
    st.write("上傳一份 PDF 文件，然後用自然語言問關於這份文件的問題！")

    uploaded_pdf = st.file_uploader("選擇 PDF 檔案", type="pdf")

    if uploaded_pdf is not None:
        # 把上傳的 PDF 暫時存到磁碟（RAG indexer 需要檔案路徑）
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_pdf.read())
            tmp_path = tmp.name

        # 只在新檔案上傳時重新 index
        if "indexed_file" not in st.session_state or \
           st.session_state.indexed_file != uploaded_pdf.name:
            with st.spinner("正在讀取並建立文件索引，請稍候..."):
                index_pdf(tmp_path, collection_name="user_document")
                st.session_state.indexed_file = uploaded_pdf.name
            st.success(f"文件索引建立完成：{uploaded_pdf.name}")
        else:
            st.info(f"已載入文件：{uploaded_pdf.name}")

        os.unlink(tmp_path)  # 刪除暫存檔

        st.subheader("問問題")
        question = st.text_input("輸入你的問題（英文效果較好）")

        if st.button("搜尋", key="rag_btn"):
            if question:
                with st.spinner("正在搜尋相關段落並生成回答..."):
                    answer = answer_with_rag(
                        question,
                        collection_name="user_document"
                    )

                st.subheader("AI 回答")
                st.write(answer)
            else:
                st.warning("請先輸入問題")