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



## How to use

### Install (Windows)
1. Download `AIAutotyper.exe` from the [latest release](https://github.com/nidhihd1/AutoTyper/releases/latest).
2. Double-click it. The app isn't signed, so Windows may show a warning. If you trust the download, click **More info**, then **Run anyway**.

### Type your own text
1. Choose **Type My Text** and paste your text.
2. Click **Start Typing**.
3. Click into the target window before the countdown ends.

Press **F8** to pause or resume, and **Esc** to stop.

### Generate with AI
1. Choose **Generate with AI** and pick a provider:
   - **Ollama** (free, runs on your computer): install it from [ollama.com](https://ollama.com), then run `ollama pull llama3.2:3b`.
   - **Gemini, OpenAI or Claude**: paste your own API key. Charges may apply.
2. Enter your prompt.
3. Click **✦ Draft** to review the text first, or **Generate & Type** to type it straight away.

### Improve text in any app
1. Keep the autotyper open and select some text in another app.
2. Press **Ctrl+Alt+A**.
3. Choose **Improve**, **Fix grammar** or **Translate**.
4. Check the preview and click **Insert**.

### Snippets
Type your text, click **Save** and give it a name. Use placeholders such as `{name}`, and the app will ask you to fill them in when you click **Use**.

### Good to know
- Line breaks are typed as **Enter**, which may send messages in chat apps.
- With Gemini, OpenAI or Claude, your text is sent to that provider.
- Don't use this in exams or assessments.
