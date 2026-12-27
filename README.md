# LangGraph & LangSmith Projects

A hands-on workspace for learning and building workflows, chatbots, memory systems, observability pipelines, and multi-agent applications with **LangGraph**, **LangChain**, and **LangSmith**.

## Repository Structure

| Folder | Description |
| :--- | :--- |
| `1.settup/` | Core LangGraph tutorials and notebooks covering installation checks, sequential & conditional workflows, prompt chaining, persistence, RAG, and Human-in-the-Loop (HITL). |
| `Langgraph-Exercise/` | 11 progressive Python exercises (`1_the_eco_bot.py` – `11_bmi_calculator.py`) practicing state schemas, reducers, routers, retry loops, quality gates, and chatbots. |
| `langraph-chatbot/` | Conversational chatbot implementations with streaming, thread management, SQLite persistence (`SqliteSaver`), tool calling (DuckDuckGo search, calculator, Alpha Vantage stock price), and Streamlit UIs. |
| `langraph_project-Blog_writing_agent/` | Multi-agent **Blog Writing Agent** (`bwa_backend.py`, `bwa_frontend.py`) using a Router → Research (Tavily) → Orchestrator → Parallel Workers → Reducer & Gemini Image Generation pipeline, plus iterative development notebooks. |
| `langsmith-masterclass/` | LangSmith tracing and evaluation examples (`1_simple_llm_call.py` – `5_langgraph.py`), including RAG pipelines (`3_rag_v1.py` – `3_rag_v4.py`) and agents. |
| `Memory/` | Short-term memory (trimming, deletion, summarization, persistence) and long-term memory notebooks (`1_stm.ipynb` – `7_ltm_implementation.ipynb`), plus a PostgreSQL `docker-compose.yml`. |
| `notes/` | PDF study notes covering LangChain vs. LangGraph and sequential workflows. |

## Prerequisites

- Python 3.11+
- Docker (optional, for the PostgreSQL database in `Memory/docker-compose.yml`)
- API keys depending on which module you run:
  - `OPENAI_API_KEY` — OpenAI models (e.g., Blog Writing Agent, LangSmith masterclass)
  - `GOOGLE_API_KEY` — Google Gemini models & image generation
  - `TAVILY_API_KEY` — Web research in the Blog Writing Agent
  - `LANGCHAIN_TRACING_V2` / `LANGCHAIN_API_KEY` — LangSmith tracing
  - `Alpha_Vantage` — Stock price tool in `langraph-chatbot/database_backend_tools.py`

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd langraph
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r langsmith-masterclass/requirements.txt
   # Additional packages used in specific modules:
   pip install langchain-google-genai google-genai tavily-python
   ```

4. **Configure environment variables**
   Create a `.env` file in the root or inside the specific project folder you are running (all `.env` files are ignored by `.gitignore`):
   ```env
   OPENAI_API_KEY=your_openai_api_key
   GOOGLE_API_KEY=your_google_api_key
   TAVILY_API_KEY=your_tavily_api_key
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your_langsmith_api_key
   Alpha_Vantage=your_alpha_vantage_key
   ```

## Running the Apps

### Blog Writing Agent (Streamlit)
```bash
cd langraph_project-Blog_writing_agent
streamlit run bwa_frontend.py
```

### LangGraph Chatbot (Streamlit + SQLite + Tools)
```bash
cd langraph-chatbot
streamlit run database_frontend.py
```

### Memory PostgreSQL Database (Docker)
```bash
cd Memory
docker compose up -d
```

## Notes

- `.env` files, virtual environments (`.venv`, `venv`, `myvenv`, `myenv`), `__pycache__`, and local SQLite databases (`*.db`, `*.db-shm`, `*.db-wal`) are excluded via `.gitignore`.
- Before pushing an existing local folder to GitHub for the first time, verify with `git status` that no `.env` or virtual environment folders are staged.
