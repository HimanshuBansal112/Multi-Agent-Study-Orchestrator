# Multi-Agent-Study-Orchestrator

[![License](https://img.shields.io/github/license/HimanshuBansal112/Multi-Agent-Study-Orchestrator.svg)](https://opensource.org/licenses/Apache-2.0)

A multi-agent study orchestration platform built with LangGraph, FastAPI, and a premium glassmorphic web interface. It coordinates multiple specialized AI agents (**Notes_Agent**, **Question_Maker_Agent**, and **Explainer_Agent**) through an **Orchestrator** manager to generate study notes, explain concepts, and create interactive quizzes in real time.

---

## Key Features

### 1. Interactive Chat Dashboard (`index.html`)
- **Real-Time Agent Status Tracker**: Sidebar indicators dynamically update (e.g. `RUNNING`) to show which agent is currently executing.
- **Immediate Tool Traces**: Displays tool execution badges (e.g. `Notes_Agent ran tool: Find_materials`) as soon as a tool starts.
- **Reasoning Process Dropdowns**: Expandable sections reveal each sub-agent's reasoning trace during execution (when using reasoning-supported models).

### 2. State Branching (Retry & Edit)
- **Backward-Scanning Checkpoint Mapping**: Maps chat bubbles to LangGraph checkpoints while correctly handling abandoned execution branches.
- **Prompt Editing**: Edit previous prompts (except the initial message) to roll back to the previous idle checkpoint (`next_node: ["__start__"]`) and create a new conversation branch.
- **Agent & Orchestrator Retry**: Retries execution from the checkpoint immediately before the selected node (e.g. `Orchestrator_Manager`).

### 3. Interactive Quiz Workspace (`quiz.html`)
- **Single-Choice MCQs**: Clickable options with correctness validation and visual feedback after submission.
- **Multiple-Choice Questions**: Multi-select (checkbox-style) questions with automatic grading for multiple correct answers.
- **Fill-in-the-Blank Questions**: Case-insensitive and whitespace-trimmed answer validation.
- **Dynamic Explanations**: Displays contextual feedback using `whenRight`, `whenWrong`, and `generalFeedback` responses after submission.

---

## Technology Stack

- **Backend:** Python, FastAPI, MCP (`MCPServer` servers; `langchain.mcp` / FastMCP client), LangGraph, LangChain, Instructor, LlamaIndex, Qdrant (local vector store), custom HTML-to-Markdown extraction, Uvicorn
- **Frontend:** HTML, CSS, JavaScript

---

**Note:** Run all commands mentioned in the Setup and Execution sections from the project's root directory.

## Setup

### 1. Install Python

### 2. Install uv

```powershell
pip install uv
```

### 3. Initialize uv

```powershell
uv init .
uv venv
```

### 4. Install requirements

```powershell
uv pip install -r requirements.txt
uv pip install --link-mode=copy --reinstall-package llama-index-core -r requirements.txt
```

> **Note:** The second command copies `llama-index-core` instead of hardlinking it from `uv`'s cache, avoiding NLTK `3.10.3+`'s `pathsec.open` hardlink error (`st_nlink=2`) when **Explainer_Agent** loads its bundled stopwords cache.

## Execution

### 1. Place the Study Material and keys

- Rename your study material PDF to `input.pdf` and place it in `DataBase/lecture notes/` (creating the folder if it does not exist, or replacing any existing placeholder file).
- Copy `DataBase/.env.example` to `DataBase/.env`, then open it in a text editor and add your API key to the `OPENROUTER_API_KEY` field. Save the file before proceeding.

### 2. Run the Backend Server

Launch the FastAPI application from the project root:

```powershell
.venv\Scripts\python.exe client.py
```

or

```powershell
uv run client.py
```

The server will start at `http://127.0.0.1:8080`.

### 3. Open the Web Interfaces

- **Chat Workspace:** http://127.0.0.1:8080/frontend/index.html
- **Quiz Workspace:** http://127.0.0.1:8080/frontend/quiz.html

### 4. View Generated Notes

- Generated study notes are saved to `DataBase/notes.html` (created automatically on startup if it does not already exist).
- It is not served by the FastAPI server — open `DataBase/notes.html` directly in a web browser (refresh the page after **Notes_Agent** updates them).
- Inline LaTeX equations (`$...$`) are rendered via MathJax loaded from a CDN, so an internet connection is needed for math formatting.
- **Tip:** Once the notes finish loading in the browser, you can use **Print → Save as PDF** to export a permanent, offline copy with the formatted equations baked in.
