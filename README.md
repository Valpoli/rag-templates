# RAG Templates

![Chat Example](./docs/chat.png)

This repository contains two **RAG (Retrieval-Augmented Generation)** projects:  
- One running locally via **Ollama**  
- One using **GitHub Models**

## Objective

Provide a base to build custom chatbots capable of:
- Answering questions based on your own documents  
- Returning both the answer and the page where the information was found  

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