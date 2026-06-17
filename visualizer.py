from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
from schema_analyzer import analyze_schema

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_analysis_with_chart(user_question, schema):
    """讓 AI 生成包含計算和畫圖的程式碼"""

    schema_description = "\n".join(
        [f"- {col}: {info['type']}" for col, info in schema.items()]
    )

    prompt = f"""You are a Python data analyst. Given a pandas DataFrame called `df` with this schema:

{schema_description}

Write Python code to answer this question: "{user_question}"

Rules:
- The DataFrame is already loaded as `df`
- `plt` (matplotlib.pyplot) is already imported and ready to use
- Store your final text answer in a variable called `result`
- Create an appropriate chart using plt (bar/line/pie) to visualize the answer
- All chart titles, axis labels, and legends must be in English, even if the question is in another language
- Do NOT call plt.show() or plt.savefig() - just create the chart with plt
- Only use pandas and matplotlib operations
- Return ONLY the Python code, no explanations, no markdown code blocks
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    code = response.choices[0].message.content
    code = code.replace("```python", "").replace("```", "").strip()
    return code

def safe_execute_with_chart(code, df, output_path="output_chart.png"):
    """執行程式碼並儲存圖表"""

    plt.figure(figsize=(8, 5))  # 建立一張新的空白畫布

    safe_globals = {
        "pd": pd,
        "df": df,
        "plt": plt,
        "__builtins__": {}
    }
    safe_locals = {}

    try:
        exec(code, safe_globals, safe_locals)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return safe_locals.get("result", "No result variable found"), None
    except Exception as e:
        plt.close()
        return None, str(e)

if __name__ == "__main__":
    df, schema = analyze_schema("sample_data.csv")

    question = "各個產品的總銷售數量分別是多少？"

    print(f"問題: {question}\n")

    code = generate_analysis_with_chart(question, schema)
    print("=== AI 生成的程式碼 ===")
    print(code)
    print()

    result, error = safe_execute_with_chart(code, df)

    if error:
        print(f"執行錯誤: {error}")
    else:
        print(f"=== 結果 ===")
        print(result)
        print("\n圖表已儲存至 output_chart.png")