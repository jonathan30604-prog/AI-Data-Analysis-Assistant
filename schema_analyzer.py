import pandas as pd

def get_schema(df):
    """分析一個已經讀入的 DataFrame，回傳 schema 資訊"""
    schema = {}
    for col in df.columns:
        dtype = str(df[col].dtype)

        if dtype in ['int64', 'float64']:
            col_type = 'numeric'
        elif dtype in ['object', 'str']:
            try:
                pd.to_datetime(df[col])
                col_type = 'datetime'
            except:
                unique_ratio = df[col].nunique() / len(df[col])
                col_type = 'categorical' if unique_ratio < 0.5 else 'text'
        else:
            col_type = 'unknown'

        schema[col] = {
            'type': col_type,
            'sample_values': df[col].unique()[:3].tolist()
        }

    return schema

def analyze_schema(csv_path):
    """讀取 CSV 檔案並分析 schema（保留原本介面，給之前的程式用）"""
    df = pd.read_csv(csv_path)
    schema = get_schema(df)
    return df, schema