# MindCare AI

MindCare AI is a calm, local-first mental wellness support chatbot built with **Python**, **Streamlit**, and **Ollama**. It provides empathetic, context-aware conversations, mood check-ins, and optional step-by-step wellness activities without relying on paid cloud APIs.

> **Important Disclaimer:** MindCare AI is an educational mental wellness support assistant. It is **not** a medical service, does not diagnose mental health conditions, does not prescribe or alter treatment, and cannot replace a qualified healthcare or mental health professional or emergency service.

## Project Structure

```text
mindcare/
├── app.py              # Streamlit UI, wellness tools, safety checks & Ollama chat logic
├── requirements.txt    # Minimal Python dependencies
└── README.md           # Project overview, privacy notes & setup instructions
```

## Features

- **ChatGPT-Inspired Light Interface:** White and soft-green wellness theme with rounded message bubbles, suggestion cards, and Enter-to-send chat input.
- **Natural Local AI Conversation:** Uses Ollama's local chat API (`http://localhost:11434/api/chat`) and passes recent conversation history so follow-up questions feel natural and continuous.
- **Mood Check-In:** Supports 10 built-in moods (*Happy, Calm, Neutral, Stressed, Anxious, Sad / Low, Angry / Frustrated, Tired, Lonely, Overwhelmed*) plus custom mood descriptions, adapting AI tone and optional suggestions.
- **Interactive Wellness Activities:** Step-by-step guidance with safety cautions across 11 categories (breathing, 5-4-3-2-1 grounding, gentle yoga, stretching, walking, relaxation, sleep routine, self-care, journaling prompts, study-break motivation, and hobbies/social connection).
- **Safety & Crisis Support:** Detects self-harm, suicidal thoughts, or immediate danger cues and immediately prioritizes compassionate emergency/crisis guidance over standard wellness suggestions.
- **Graceful Error Handling:** Detects if Ollama is offline or no local model is installed and displays clear recovery instructions without crashing or losing chat history.

## Privacy & Storage

- **No Cloud AI APIs:** Chat prompts are sent only to your local Ollama server (`http://localhost:11434`).
- **Session-Only Memory:** Conversations are stored in Streamlit's in-memory `st.session_state` for your current browser session only. Nothing is written to a database or external server, and clicking **Clear Chat** or closing the session clears it.
- **Minimal Data:** MindCare AI never asks for passwords, ID numbers, or unnecessary personal details.

## Requirements

- Python 3.10+ (tested on Python 3.14)
- `streamlit` and `requests` (see `requirements.txt`)
- [Ollama](https://ollama.com/) running locally with at least one downloaded chat model (for example, `qwen2.5:1.5b` on 8 GB RAM systems)

## Running Locally

1. Ensure dependencies are installed in your Python environment:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Ollama (if not already running) and ensure a model is pulled:
   ```bash
   ollama serve
   ollama pull qwen2.5:1.5b
   ```
3. Launch MindCare AI:
   ```bash
   streamlit run app.py
   ```
4. Open the local URL shown in your terminal (typically `http://localhost:8501`).
