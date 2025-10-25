import os

import PyPDF2
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from prompts import collection_name
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def load_env_variables():
    load_dotenv()
    return os.getenv("GITHUB_TOKEN")


def initialize_openai_client(api_key):
    return OpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=api_key,
    )


def emb_text(openai_client, text):
    return openai_client.embeddings.create(input=text, model="text-embedding-3-large").data[0].embedding


def initialize_qdrant_client(host="localhost", port=6333):
    return QdrantClient(host, port=port)


def delete_qdrant_collection(qdrant_client, collection_name):
    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)
        print(f"Collection {collection_name} supprimée avec succès")


def create_qdrant_collection(qdrant_client, collection_name, embedding_dim):
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )
        print(f"Collection {collection_name} créée avec succès")


def get_pdf_content(documentation_path):
    pdf_content = []
    with open(documentation_path, "rb") as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            pdf_content.append((page_num + 1, page_text))
    return pdf_content


def split_in_chunk(content, chunk_size, overlap):
    full_chunked_content = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )
    for i in range(len(content)):
        split_content = text_splitter.split_text(content[i][1])
        for text_part in split_content:
            full_chunked_content.append((content[i][0], text_part))
    return full_chunked_content


def index_documents(documents, collection_name, qdrant_client, openai_client):
    for i, doc in enumerate(documents):
        print(i)
        text = doc[1]
        embedding = emb_text(openai_client, text)
        qdrant_client.upsert(
            collection_name=collection_name,
            points=[{"id": i, "vector": embedding, "payload": {"page_num": doc[0], "text": text}}],
        )
    print("Documents indexés avec succès dans Qdrant")


def number_of_calls(doc_name):
    content = get_pdf_content("documents/" + doc_name)
    content = content[:3]
    docs = split_in_chunk(content, 800, 100)
    nb_calls = len(docs)
    print("Nombre de calls api: ", nb_calls)
    return nb_calls


def ingestion_pipeline(doc_name):
    github_token = load_env_variables()
    openai_client = initialize_openai_client(github_token)
    qdrant_client = initialize_qdrant_client()
    embedding_dim = 3072

    delete_qdrant_collection(qdrant_client, collection_name)
    create_qdrant_collection(qdrant_client, collection_name, embedding_dim)

    content = get_pdf_content("documents/" + doc_name)
    content = content[:3]
    docs = split_in_chunk(content, 800, 100)
    index_documents(docs, collection_name, qdrant_client, openai_client)
    print("ingestion terminée")


if __name__ == "__main__":
    doc_name = "1.Fish and Fisheries of India.pdf"
    number_of_calls(doc_name)
    ingestion_pipeline(doc_name)
