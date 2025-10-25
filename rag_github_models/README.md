# RAG no cost Template

This project provides a foundation for building **custom RAG-based chatbots**.

- The chatbot returns both the **answer to the user’s question** and the **page number** where the information was found.

![Chat Example](./docs/chat.png)

---

## Stack

- Python  
- Streamlit  
- LangChain  
- GitHub model : Embedding : text-embedding-3-large | LLM : gpt-4o-mini
- Qdrant  
- Docker → used for the Qdrant container  
- uv, Ruff, Pre-commit → development tools

---

## Installation

```bash
# Clone the repository
git clone git@github.com:Valpoli/rag.git
cd rag/rag_fully_local

# Install dependencies
uv sync

# Install Docker
sudo apt install docker.io

# Run Qdrant in Docker
sudo docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
sudo docker start qdrant

# Set up the GitHub token for GitHub Models
echo "GITHUB_TOKEN=<your_token_here>" > .env

# Launch the Streamlit app
uv run streamlit run app.py
````

## Project Overview

A classic **RAG architecture** includes three main steps:

![RAG Diagram](./docs/rag.jpeg)

### Main Components

#### `ingestion.py`
- Converts documents into embeddings  
- Splits text into chunks and stores them in a vector database  
- Each chunk keeps a reference to its page number

#### `rag.py`
- Retrieves the top 3 most relevant results from the database  
- Generates a final answer using those results  
- Returns both the response text and the associated page numbers  

#### `app.py`
- Streamlit web interface for chatting with the RAG model  
- Handles message history, user input, and PDF uploads  