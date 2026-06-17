from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def generate_code(user_question, schema):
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
    return code.replace("```python", "").replace("```", "").strip()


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

Fix the code. `plt` (matplotlib.pyplot) is available.
Store the final text answer in a variable called `result`.
All chart titles, axis labels, and legends must be in English.
Return ONLY the corrected Python code, no explanations, no markdown.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    code = response.choices[0].message.content
    return code.replace("```python", "").replace("```", "").strip()


def execute_code(code, df):
    """在沙盒中執行程式碼並產生圖表"""
    plt.figure(figsize=(8, 5))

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
        fig = plt.gcf()  # 取得目前的圖表物件
        return safe_locals.get("result", "No result variable found"), fig, None
    except Exception as e:
        plt.close()
        return None, None, str(e)


def run_agent(user_question, df, schema, max_retries=3):
    """完整流程：生成程式碼 -> 執行 -> 失敗則自我修正"""
    code = generate_code(user_question, schema)

    for attempt in range(1, max_retries + 1):
        result, fig, error = execute_code(code, df)

        if error is None:
            return {
                "success": True,
                "result": result,
                "figure": fig,
                "code": code,
                "attempts": attempt
            }
        else:
            if attempt < max_retries:
                code = fix_code(code, error, schema)
            else:
                return {
                    "success": False,
                    "error": error,
                    "code": code,
                    "attempts": attempt
                }