from openai import OpenAI
from dotenv import load_dotenv
import os
import json
from schema_analyzer import analyze_schema

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def create_plan(user_question, schema):
    """讓 LLM 根據問題和 schema 產生分析計畫"""
    
    schema_description = "\n".join(
        [f"- {col}: {info['type']} (samples: {info['sample_values']})" 
         for col, info in schema.items()]
    )
    
    prompt = f"""You are a data analysis planner. Given a dataset schema and a user question, 
create a step-by-step analysis plan.

Dataset schema:
{schema_description}

User question: "{user_question}"

Respond ONLY in JSON format with this structure:
{{
    "relevant_columns": ["col1", "col2"],
    "operation": "groupby/filter/sort/aggregate/etc",
    "steps": ["step 1 description", "step 2 description"],
    "chart_type": "bar/line/pie/none"
}}
"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    
    plan = json.loads(response.choices[0].message.content)
    return plan

if __name__ == "__main__":
    df, schema = analyze_schema("sample_data.csv")
    
    question = "哪個產品的總銷售數量最多？"
    plan = create_plan(question, schema)
    
    print(f"問題: {question}\n")
    print("=== AI 分析計畫 ===")
    print(json.dumps(plan, indent=2, ensure_ascii=False))