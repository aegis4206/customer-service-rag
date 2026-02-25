windows環境
winget install --id=Python.Python.3.11 -e

安裝ollama
ollama pull qwen3:8b
ollama pull bge-m3

建立特定環境python
C:\Users\syste\AppData\Local\Programs\Python\Python311\python.exe -m venv venv

開啟權限
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

進入特定環境
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python rag_system.py
python api_server.py

開發環境熱重載
uvicorn api_server:app --reload --host 0.0.0.0 --port 8000