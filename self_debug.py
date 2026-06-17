from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
from schema_analyzer import analyze_schema
from code_executor import generate_code, safe_execute

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def fix_code(broken_code, error_message, schema):
    """把錯誤訊息給 AI，請它修正程式碼"""
    
    schema_description = "\n".join(
        [f"- {col}: {info['type']}" for col, info in schema.items()]
    )
    
    prompt = f"""The following Python code produced an error when run on a DataFrame `df` with this schema:

{schema_description}

Code:
{broken_code}

Error:
{error_message}

Fix the code. Store the final answer in a variable called `result`.
Return ONLY the corrected Python code, no explanations, no markdown.
"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    code = response.choices[0].message.content
    code = code.replace("```python", "").replace("```", "").strip()
    return code

def run_with_self_debug(user_question, df, schema, max_retries=3):
    """執行程式碼，失敗就自我修正，最多重試 max_retries 次"""
    
    code = generate_code(user_question, schema)
    
    for attempt in range(1, max_retries + 1):
        print(f"--- 第 {attempt} 次嘗試 ---")
        print(f"程式碼:\n{code}\n")
        
        result, error = safe_execute(code, df)
        
        if error is None:
            print(f"成功！結果: {result}")
            return result
        else:
            print(f"錯誤: {error}\n")
            if attempt < max_retries:
                print("AI 正在修正程式碼...\n")
                code = fix_code(code, error, schema)
            else:
                print("已達最大重試次數，放棄。")
                return None

if __name__ == "__main__":
    df, schema = analyze_schema("sample_data.csv")
    
    # 故意問一個容易讓 AI 寫錯的問題（欄位名稱不存在）
    question = "計算每個地區的平均訂單金額（quantity乘以price），哪個地區最高？"
    
    run_with_self_debug(question, df, schema)