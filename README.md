# AI Chatbot — DialoGPT-small

A simple conversational chatbot built with Python, PyTorch, Hugging Face Transformers, and Streamlit.

## Model
- `microsoft/DialoGPT-small`

## Run locally

Use Python 3.11 if possible.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux:
```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md`.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose your repository and branch.
4. Set the main file path to `app.py`.
5. Select **Deploy**.

The first deployment downloads the model, so startup can take several minutes. The free hosting resources may be limited because PyTorch and the model require memory.

## Notes
- The original notebook used a terminal-style `input()` loop. `app.py` replaces it with Streamlit's chat interface.
- The model name is consistently set to `microsoft/DialoGPT-small`.
- DialoGPT-small is a relatively small conversational model and may produce generic or inaccurate answers. Do not treat it as a source of verified facts.
