from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
from schema_analyzer import analyze_schema

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_code(user_question, schema):
    """讓 LLM 直接寫出 pandas 程式碼"""
    
    schema_description = "\n".join(
        [f"- {col}: {info['type']}" for col, info in schema.items()]
    )
    
    prompt = f"""You are a Python data analyst. Given a pandas DataFrame called `df` with this schema:

{schema_description}

Write Python code to answer this question: "{user_question}"

Rules:
- The DataFrame is already loaded as `df`
- Store your final answer in a variable called `result`
- Only use pandas operations
- Return ONLY the Python code, no explanations, no markdown code blocks
"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    code = response.choices[0].message.content
    # 去掉可能的 markdown 標記
    code = code.replace("```python", "").replace("```", "").strip()
    return code

def safe_execute(code, df):
    """在受限環境中執行程式碼"""
    
    # 只允許用到這些東西
    safe_globals = {
        "pd": pd,
        "df": df,
        "__builtins__": {}  # 禁止所有內建危險函數（如 open, exec, import）
    }
    safe_locals = {}
    
    try:
        exec(code, safe_globals, safe_locals)
        return safe_locals.get("result", "No result variable found"), None
    except Exception as e:
        return None, str(e)

if __name__ == "__main__":
    df, schema = analyze_schema("sample_data.csv")
    
    question = "哪個產品的總銷售數量最多？"
    
    print(f"問題: {question}\n")
    
    code = generate_code(question, schema)
    print("=== AI 生成的程式碼 ===")
    print(code)
    print()
    
    result, error = safe_execute(code, df)
    
    if error:
        print(f"執行錯誤: {error}")
    else:
        print(f"=== 結果 ===")
        print(result)