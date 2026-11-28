@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERRO] Ambiente virtual .venv nao encontrado!
    exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
