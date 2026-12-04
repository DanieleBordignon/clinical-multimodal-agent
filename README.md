# Clinical Multimodal Agent

> **An Agentic Multimodal System for Speech Transcription, Visual Scene Understanding, and Automated Neurocognitive Assessment in Clinical Video**

A comprehensive, Apple Silicon-optimized pipeline designed for transcribing and analyzing clinical videos (surgical reviews, clinical cognitive assessments, naming tests).

Built with **Python**, **Streamlit**, **MLX-Whisper**, **LangGraph**, and local/remote Vision-Language & Large Language Models (**Moondream**, **Qwen**, **Gemma**).

---

## 🌟 Key Features

* **Direct Audio Processing (No VAD Chopping)**: Native Whisper parameter filtering (`condition_on_previous_text=False`, `no_speech_threshold=0.6`) preserving sentence rhythm, punctuation, and medical terminology.
* **Apple Silicon Accelerated**: Utilizes `mlx-whisper` and native Apple Silicon GPU optimizations for ultra-fast local inference.
* **Agentic Graph Workflow**: Powered by LangGraph (`extractor` ➔ `transcriber` ➔ `vision_scene` ➔ `evaluator`) with selective step execution and node result caching (`experiments/<exp_name>/state.json`).
* **Multimodal Visual Stimulus Pairing**: Detects scene transitions at 4 fps to extract key video frames, pairing visual stimulus descriptions from Vision-Language Models with synchronized speech intervals.
* **Automated Neurocognitive Assessment**: Performs binary cognitive scoring (`Corretto` / `Errato`), accounts for valid synonyms and ASR transcript slips, isolates off-task conversational talk, and computes diagnostic confusion matrices (TP, TN, FP, FN, Sensitivity, Specificity, F1-score).
* **Manual Annotation & Academic Benchmarking**:
  * `annotator.py`: Ground-truth review tool for Whisper ASR (WER %, CER %, Word Accuracy) and Visual Naming Tests.
  * `aggregate_report.py`: Cross-video statistical aggregation and CSV export for scientific research.
  * `track_experiments.py`: Status audit of generation and manual annotation progress across all experiments.
  * `llm_chat.py`: Chat playground for testing local and remote LLMs.

---

## 📋 Quickstart

### 1. Prerequisites
* Python 3.10+
* [uv](https://astral.sh/uv) (recommended package manager)
* [Ollama](https://ollama.ai/) for local models (e.g., `moondream`, `gemma`)

### 2. Setup Environment
```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 3. Configuration
Copy the example environment file and add your credentials:
```bash
cp .env.example .env
```
* Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` if connecting to a remote LLM server.

### 4. Running the Applications
* **Main Transcription & Analysis Pipeline**:
  ```bash
  streamlit run app_gui.py
  ```
* **Manual Ground-Truth Annotation Tool**:
  ```bash
  streamlit run annotator.py
  ```
* **Cross-Video Aggregate Reporting**:
  ```bash
  streamlit run aggregate_report.py
  ```
* **Experiment Status Tracker**:
  ```bash
  streamlit run track_experiments.py
  ```
* **LLM Chat Playground**:
  ```bash
  streamlit run llm_chat.py
  ```
* **Command-Line Multi-LLM Evaluation** (reuses saved transcription and vision, configurations in `eval_configs.json`, created from `eval_configs.example.json`):
  ```bash
  python run_evaluations.py run --config eval_configs.json --dry-run
  python run_evaluations.py run --config eval_configs.json
  python run_evaluations.py archive --keep gemini --dry-run
  python run_evaluations.py status
  ```
