import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import os

# 初始化向量模型（第一次執行會下載模型，約 80MB，需要等一下）
model = SentenceTransformer('all-MiniLM-L6-v2')

# 初始化 ChromaDB（資料存在本地 chroma_db 資料夾）
client = chromadb.PersistentClient(path="./chroma_db")

def load_pdf(pdf_path):
    """讀取 PDF，修復軟換行問題"""
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    
    # 修復軟換行：如果換行前的字不是句子結尾（沒有句號、問號等）
    # 就把換行換成空格，合併被拆斷的單字
    import re
    # 把「不是句子結尾的換行」換成空格
    full_text = re.sub(r'(?<![.!?])\n(?=[a-z])', ' ', full_text)
    
    return full_text

def split_into_chunks(text, chunk_size=500, overlap=50):
    """按句子邊界切割，避免切斷單字或句子"""
    # 先按段落分割
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        # 如果加入這段後超過 chunk_size，先存目前的 chunk
        if len(current_chunk) + len(para) > chunk_size and current_chunk:
            # 過濾規則 1：太短跳過
            if len(current_chunk.strip()) >= 100:
                # 過濾規則 2：目錄格式跳過
                dot_lines = [l for l in current_chunk.split('\n') if '.....' in l]
                dot_ratio = len(dot_lines) / max(len(current_chunk.split('\n')), 1)
                if dot_ratio <= 0.3:
                    chunks.append(current_chunk)
            current_chunk = current_chunk[-overlap:] + "\n" + para
        else:
            current_chunk += "\n" + para
    
    # 最後一個 chunk
    if current_chunk.strip() and len(current_chunk.strip()) >= 100:
        chunks.append(current_chunk)
    
    return chunks

def index_pdf(pdf_path, collection_name="graduate_report"):
    """讀取 PDF，切段，向量化，存進 ChromaDB"""

    print(f"讀取 PDF: {pdf_path}")
    text = load_pdf(pdf_path)
    print(f"總字數: {len(text)}")

    print("切割成段落...")
    chunks = split_into_chunks(text)
    print(f"共 {len(chunks)} 個段落")

    # 建立或取得 collection（就像資料庫裡的一張表）
    try:
        client.delete_collection(collection_name)  # 如果已存在就先刪掉重建
    except:
        pass
    collection = client.create_collection(collection_name)

    print("向量化並存入資料庫...")
    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk]
        )
        if (i + 1) % 10 == 0:
            print(f"  進度: {i+1}/{len(chunks)}")

    print(f"完成！共存入 {len(chunks)} 個段落")
    return collection

if __name__ == "__main__":
    index_pdf("GRADUATE REPORT.pdf")