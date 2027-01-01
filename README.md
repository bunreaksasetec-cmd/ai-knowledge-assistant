# AI Knowledge Assistant

**Intelligent Document Understanding Powered by RAG.**

Upload PDF or TXT documents, ask questions in plain language, and get answers with
file and page references. Everything runs on your own computer with
[Ollama](https://ollama.com), so there are no paid APIs and no API keys.

## Main features

- Multiple PDF and TXT uploads with a processing status for each file
- Answers based on your documents, with numbered source references and page numbers
- Says "I couldn't find that information" instead of guessing
- Follow-up questions ("When does it expire?")
- Activate, deactivate or remove documents; duplicates are detected by content
- Dashboard and analytics: documents, chunks, questions, connection status
- Settings: model, top-k, chunk size, overlap, temperature, similarity threshold
- Clear errors for empty, corrupted, password-protected and scanned PDFs
- Prompt-injection defences and a local-only web server

## Technology stack

| Part | Tool | Why |
|---|---|---|
| Language | Python 3.11+ | Standard language for AI work |
| Interface | Streamlit + custom CSS | Web apps written in Python |
| AI framework | LangChain | Text splitting, messages, model interface |
| LLM | Llama 3.2 through Ollama | Free and runs locally |
| Embeddings | all-MiniLM-L6-v2 (Sentence Transformers) | Small, fast, good for English |
| Vector database | ChromaDB | Stores vectors on disk and searches them |
| PDF reading | pypdf | Pure Python text extraction |
| Testing | pytest | Automated tests |

## RAG architecture

RAG means **Retrieval-Augmented Generation**: first *retrieve* the relevant parts of
your documents, then let the language model *generate* an answer from only those parts.

```mermaid
flowchart TD
    subgraph Indexing["1. Indexing (when you upload)"]
        A[PDF or TXT] --> B[Validate file]
        B --> C[Extract text per page]
        C --> D[Clean and split into chunks]
        D --> E[Embedding model]
        E --> F[(ChromaDB)]
    end
    subgraph Answering["2. Answering (when you ask)"]
        Q[Question] --> R{Follow-up?}
        R -- yes --> S[LLM rewrites it as a full question]
        R -- no --> T[Embedding model]
        S --> T
        T --> F
        F --> U[Top-k chunks above the threshold]
        U -- none --> N[Reply: not found]
        U -- found --> P[Prompt: rules + excerpts + question]
        P --> L[Llama 3.2 in Ollama]
        L --> O[Filter the output]
        O --> V[Answer with sources]
    end
```

## How the application works

1. **Upload.** The file type, size and content are checked. Text is read page by page.
2. **Chunking.** Long text is cut into pieces of about 800 characters that overlap by
   120, so a sentence on a boundary is not lost. A chunk never crosses a page, which
   keeps page numbers exact.
3. **Embedding.** Each chunk becomes a list of 384 numbers that represents its meaning.
4. **Storage.** ChromaDB saves the numbers, the text and the metadata (document ID,
   file name, page) in `data/chroma_db`.
5. **Question.** Your question is embedded with the *same* model.
6. **Retrieval.** The closest chunks are found using cosine similarity.
7. **Generation.** Llama 3.2 receives the rules, the chunks and your question.
8. **Citations.** Numbers such as `[1]` in the answer are linked to file and page.

Questions like "Summarize these documents" have no specific words to search for, so
the app sends passages sampled evenly across each document instead. For long files
this is an overview of samples, not a reading of every page.

## Installation on Windows

1. Install [Python 3.11 or newer](https://www.python.org/downloads/windows/)
   (tick "Add Python to PATH") and [Git](https://git-scm.com/download/win).
2. Install Ollama (next section).
3. Double-click **`setup.bat`**. It creates `venv`, installs the packages, runs the tests
   and offers to download the model.

Manual alternative (Command Prompt, inside the project folder):

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## How to install Ollama

Download it from <https://ollama.com/download/windows> and run the installer. It then
runs in the system tray and listens on `http://localhost:11434`.

## Download the AI models

```bat
ollama pull llama3.2
```

This is about 2 GB; 8 GB of RAM is recommended. On a smaller computer use
`ollama pull llama3.2:1b` and choose it on the Settings page. The embedding model
(about 90 MB) downloads automatically the first time.

## Run the project

Double-click **`start.bat`**, or:

```bat
venv\Scripts\activate
streamlit run app.py
```

Then open <http://localhost:8501>.

## Example questions

- Summarize these documents
- What are the main topics?
- How many days of annual leave do employees get?
- When does it expire?  *(follow-up)*
- What requirements or rules are described?

## Project structure

```text
AI_Intern/
├── app.py                  Entry point and navigation
├── setup.bat / start.bat   Windows installation and start-up
├── requirements.txt
├── src/                    Application logic (no UI code)
│   ├── config.py           Environment variables and validated settings
│   ├── document_loader.py  File checks and text extraction
│   ├── text_processor.py   Cleaning and chunking
│   ├── embeddings.py       Sentence Transformers
│   ├── vector_store.py     ChromaDB search
│   ├── library.py          Document list, duplicates, removal
│   ├── prompts.py          Prompts and injection defences
│   ├── ollama_service.py   Ollama connection
│   └── rag_pipeline.py     Retrieval and generation
├── views/                  Dashboard, AI Assistant, Documents, Analytics, Settings
├── components/             Sidebar, cards, chat and upload widgets
├── assets/styles.css
├── tests/
├── scripts/check_setup.py
├── docs/                   Screenshots
└── data/                   Your documents and database (ignored by Git)
```

## Testing

Tested with Python 3.14 on Windows and 3.13 on Linux.

```bat
venv\Scripts\activate
pytest
```

Unit tests use a fake embedding model and a mocked LLM, so they are fast and offline.
The tests in `tests/test_integration.py` use the real embedding model and Ollama, and
are skipped automatically when these are not available.

## Security

- Only PDF and TXT, checked by content as well as name, with size and page limits
- Files are stored under a hash, never under the uploaded name
- Document text is treated as untrusted data inside a randomly marked block
- The model has no tools, and remote images and links are removed from answers
- The web server only accepts connections from this computer; no secrets are needed

## Limitations

- A small local model can still misread or miss information. Check the cited source.
- Prompt-injection defences reduce the risk but cannot remove it completely.
- Scanned PDFs need OCR first. Tables and multi-column layouts may extract poorly.
- The default embedding model is designed for English. For other languages such as
  Khmer, set `EMBEDDING_MODEL` in `.env` (see `.env.example`), then upload again.
- Chat history lasts for the browser session. This is a single-user, local application.

## Screenshots

Taken with demo documents. Replace them with your own if you like.

![Dashboard](docs/screenshots/dashboard.png)
![AI Assistant](docs/screenshots/chat.png)
![Documents](docs/screenshots/documents.png)

## Future improvements

- OCR for scanned PDFs, and DOCX support
- Hybrid search (keywords + vectors) and a re-ranking model
- An evaluation set that measures retrieval accuracy
- Saved chat sessions and user accounts
- Docker image
