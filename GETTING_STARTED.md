# Getting Started: Clinical Multimodal Agent

Welcome to the **Clinical Multimodal Agent** project. This guide will help you configure your local environment and launch the application suite in just a few minutes.

## 📋 Prerequisites

1. **Python 3.10+** installed.
2. **uv** installed (recommended ultra-fast package manager). You can install it via:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # or via Homebrew on macOS:
   brew install uv
   ```
3. **Ollama** installed and running on your Mac. Pull the default Vision-Language Model:
   ```bash
   ollama pull moondream
   ```
4. *(Optional)* Address and API key of a remote LLM server with an OpenAI-compatible API, if you use one.

## ⚙️ Installation

1. **Create and activate the virtual environment:**
   ```bash
   uv venv --python 3.10
   source .venv/bin/activate
   ```

2. **Install project dependencies:**
   ```bash
   uv pip install -r requirements.txt
   ```

## 🔐 Environment Configuration

Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Populate `OPENAI_API_KEY` and `OPENAI_BASE_URL` if connecting to a remote LLM server (e.g., `qwen3.8-27b`, `gemma-4-26b`, `llama-3.3-70b`).

## 🚀 Running the Applications

Once the environment is active and dependencies are installed, you can launch any of the specialized Streamlit applications:

### 1. Main Pipeline (`app_gui.py`)
Runs the complete multimodal analysis pipeline (Whisper ASR, Scene Detection VLM, Cognitive LLM Evaluation):
```bash
streamlit run app_gui.py
```

### 2. Ground-Truth Annotation Tool (`annotator.py`)
Review audio segments, inspect extracted stimulus frames, score patient responses, and benchmark multiple LLMs with diagnostic confusion matrices:
```bash
streamlit run annotator.py
```

### 3. Cross-Video Aggregate Reporting (`aggregate_report.py`)
Computes macro-level multi-regime statistical evaluation (Ideal Case vs Real World vs Audio Quality regimes) and generates scientific CSV reports:
```bash
streamlit run aggregate_report.py
```

### 4. Experiment Status Tracker (`track_experiments.py`)
Audits generation completion across all recorded sessions and monitors manual validation progress:
```bash
streamlit run track_experiments.py
```

### 5. LLM Chat Playground (`llm_chat.py`)
Tests local (Ollama) and remote LLMs interactively with streaming output, custom system prompts and latency diagnostics:
```bash
streamlit run llm_chat.py
```
