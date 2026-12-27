@echo off
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --onefile --windowed --name AIAutotyper --collect-all customtkinter --collect-all keyring autotyper.py
pause