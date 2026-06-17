import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
model = SentenceTransformer('all-MiniLM-L6-v2')
client_chroma = chromadb.PersistentClient(path="./chroma_db")

def retrieve(question, collection_name="graduate_report", top_k=3):
    """把問題向量化，找出最相關的 top_k 個段落"""
    
    collection = client_chroma.get_collection(collection_name)
    question_embedding = model.encode(question).tolist()
    
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )
    
    return results['documents'][0]  # 回傳最相關的段落列表

def answer_with_rag(question, collection_name="graduate_report"):
    """完整 RAG 流程：搜尋相關段落 → 給 AI 當背景 → 回答問題"""
    
    print(f"問題: {question}\n")
    
    # 第一步：搜尋最相關的段落
    relevant_chunks = retrieve(question, collection_name)
    
    print("=== 找到的相關段落 ===")
    for i, chunk in enumerate(relevant_chunks):
        print(f"[段落 {i+1}] {chunk[:150]}...")
    print()
    
    # 第二步：把相關段落組合成 context
    context = "\n\n".join(
        [f"[Reference {i+1}]: {chunk}" for i, chunk in enumerate(relevant_chunks)]
    )
    
    # 第三步：把 context + 問題給 AI
    prompt = f"""You are an assistant answering questions about a research report.
    
Use ONLY the following excerpts from the report to answer the question.
If the answer is not in the excerpts, say "I cannot find this information in the report."

Excerpts:
{context}

Question: {question}

Answer:"""
    
    response = client_openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    answer = response.choices[0].message.content
    print(f"=== AI 回答 ===\n{answer}")
    return answer

if __name__ == "__main__":
    # 測試幾個問題
    questions = [
        "What is the main purpose of this research?",
        "What sensors or hardware were used in this project?",
        "What were the main findings or conclusions?"
    ]
    
    for q in questions:
        answer_with_rag(q)
        print("\n" + "="*50 + "\n")