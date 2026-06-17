# AI Data Analysis Assistant

An LLM-powered autonomous data analysis system that allows users to upload data files and query them using natural language.

## Features

### CSV Data Analysis
- **Schema Understanding**: Automatically infers column types (numeric, categorical, datetime)
- **Query Planning**: Translates natural language questions into structured analysis plans
- **Sandboxed Code Execution**: AI-generated pandas code runs in a restricted environment for safety
- **Self-Debugging Loop**: Automatically detects and corrects code errors (up to 3 retries)
- **Visualization Generation**: Automatically produces appropriate charts (bar, line, pie)

### PDF Document Q&A (RAG)
- **Document Indexing**: Splits PDF into chunks and vectorizes using sentence-transformers
- **Semantic Search**: Retrieves most relevant passages using vector similarity (ChromaDB)
- **Grounded Answers**: AI answers based only on retrieved content, avoiding hallucination

## System Architecture

    User Question
         ↓
    Schema Understanding → Query Planning
         ↓
    Code Generation (GPT-4o-mini)
         ↓
    Sandboxed Execution → Error? → Self-Debug → Retry
         ↓
    Result + Visualization

## Tech Stack

- **LLM**: OpenAI GPT-4o-mini
- **Vector DB**: ChromaDB
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Data Processing**: pandas, matplotlib
- **UI**: Streamlit
- **PDF Parsing**: pypdf

## Setup

**1. Clone the repository**

    git clone https://github.com/jonathan30604-prog/AI-Data-Analysis-Assistant.git
    cd AI-Data-Analysis-Assistant

**2. Create virtual environment and install dependencies**

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

**3. Add your OpenAI API key**

Create a `.env` file in the root folder with the following content:

    OPENAI_API_KEY=your_key_here

**4. Run the app**

    streamlit run app.py

## Project Structure

    ai-data-analysis-assistant/
    ├── app.py              # Streamlit UI (CSV + PDF modes)
    ├── agent.py            # LLM agent: code generation, sandboxed execution, self-debugging
    ├── schema_analyzer.py  # CSV schema inference
    ├── rag_indexer.py      # PDF chunking and vectorization
    ├── rag_retriever.py    # Semantic search and RAG answering
    ├── sample_data.csv     # Sample dataset for testing
    └── requirements.txt    # Python dependencies

## Demo

### CSV Analysis
Upload any CSV file and ask questions in natural language:
- "Which product has the highest total sales?"
- "Show me monthly revenue trends"
- "What is the average order value by region?"

### PDF Q&A
Upload any PDF document and ask questions about its content:
- "What are the main findings of this research?"
- "What hardware components were used?"
- "Summarize the methodology section"