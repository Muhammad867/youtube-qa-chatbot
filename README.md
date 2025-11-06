# 🎥 YouTube Chat with AI (Streamlit + LangChain + Gemini)

This is a **Streamlit web application** that allows you to **chat with any YouTube video**.  
It works by fetching the video's transcript, using AI to understand and index its content,  
and providing a chat interface where you can ask questions about the video.

---

## 🚀 Features

- 🎬 **Load Any Video** — Paste any YouTube video URL.
- 🌍 **Language Selection** — Automatically detects and lets you choose from all available transcript languages.
- 🤖 **AI-Powered Q&A** — Uses a Retrieval-Augmented Generation (RAG) model to answer your questions.
- 💬 **Web-Based UI** — Built with Streamlit for a clean, interactive chat interface.
- 🧠 **Powered by LangChain** — Combines LangChain, FAISS, and Google’s Gemini model to power the chat logic.

---

## 🛠️ Tech Stack

| Component | Technology |
|------------|-------------|
| **App Framework** | Streamlit |
| **Language Model** | Google Gemini |
| **Framework** | LangChain |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` |
| **Vector Store** | FAISS |
| **Transcript Extraction** | `youtube-transcript-api` |

---

## ⚙️ Installation

Follow these steps to run the project on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```

### 2. Create and Activate a Virtual Environment (Recommended)

#### For Windows:
```bash
python -m venv venv
.env\Scriptsctivate
```

#### For macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

## 🔧 Configuration

This project uses **Google's Gemini AI model**, which requires an API key.

1. Create a file named `.env` in the main project folder.
2. Add your Google API key in the following format:

```bash
GOOGLE_API_KEY="YOUR_SECRET_API_KEY_HERE"
```

> ⚠️ The `.gitignore` file is already configured to exclude `.env`,  
> so your secret keys will not be pushed to GitHub.

---

## ▶️ Run the App

Once your environment is set up and the API key is configured, start the app with:

```bash
streamlit run app.py
```

Streamlit will automatically open the application in your browser.

---

## 🧩 How It Works

1. Extracts transcript using `youtube-transcript-api`.
2. Splits text into chunks and creates embeddings with HuggingFace.
3. Stores embeddings in a FAISS vector database.
4. Uses LangChain + Gemini model for question-answering via RAG.
5. Displays responses interactively in the Streamlit chat UI.

---

## 📁 Project Structure

```
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

---

## 🤝 Contributing

Pull requests are welcome!  
For major changes, please open an issue first to discuss what you’d like to change.

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

**Made with ❤️ using Streamlit, LangChain, FAISS, and Gemini AI.**
