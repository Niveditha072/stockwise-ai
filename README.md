
# Free Streamlit Chatbot (Ollama + optional web search)

A fully local, free chatbot built with **Streamlit** and **Ollama**. It can optionally do web search (DuckDuckGo) and cite sources.

## Why this is free
- **Ollama** runs open models locally (no paid API keys). You download models once and run them offline.
- **DuckDuckGo Search** is used via an open-source library without an API key (respect rate limits).

## Quick Start

1. **Install Python 3.10+** and **pip**.
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Install Ollama**:
   - macOS/Linux:
     ```bash
     curl -fsSL https://ollama.com/install.sh | sh
     ```
   - Windows: download and install from the Ollama website, then run the Ollama app.
5. **Pull one or more models** (in a terminal):
   ```bash
   ollama pull llama3.1:8b
   ollama pull qwen2:7b
   ollama pull phi3:mini
   ```
6. **Run the app**:
   ```bash
   streamlit run app.py
   ```

Open the URL Streamlit prints (usually http://localhost:8501) and start chatting.
Toggle **Use web search** in the sidebar for fresher, source-grounded answers.

## Notes & Tips
- If the app says Ollama isn't reachable, ensure the Ollama service/app is running locally.
- The first reply from a new model can be slow while it loads into memory.
- Smaller models like `phi3:mini` use less RAM but are less capable. `llama3.1:8b` is a good balance.
- Web search can improve factual accuracy. The app will list sources at the end of the response.

## Troubleshooting
- **Port conflicts**: If Streamlit or Ollama ports are busy, close other apps or change the port with `streamlit run app.py --server.port 8502`.
- **Model not found**: Pull it first: `ollama pull llama3.1:8b`.
- **SSL errors on fetch**: Some pages may block scraping; the app falls back to snippets.

Enjoy!
