# AI Autotyper

Draft with AI (Ollama, Gemini, OpenAI or Claude), review, then type into any window.

## Run
    python -m pip install -r requirements.txt
    python autotyper.py

## Features
- Ctrl+Alt+A on selected text: Improve, Fix grammar or Translate, preview, Insert
- Snippets with `{name}` placeholders
- Pauses if the target window changes (Windows only). F8 resumes, Esc stops
- API keys stored in your OS keychain

Note: Insert types line breaks as Enter, which sends the message in many chat apps.

## Build a Windows app
Run `build.bat`. The app is created at `dist\AIAutotyper.exe`.

## Demo
Record a short GIF with ScreenToGif, save it as `demo.gif` here, then add:
`![Demo](demo.gif)`
