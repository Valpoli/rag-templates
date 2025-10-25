import argparse

from ingestion import embed_content, initialize_qdrant_client
from openai import OpenAI
from prompts import collection_name, system_prompt, user_prompt


def search_similar_text(query_text, collection_name, qdrant_client, top_k=3):
    query_embedding = embed_content(query_text)
    search_results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
    ).points
    # for i, result in enumerate(search_results):
    #    print(f"\n🔹 Résultat {i+1} (Score: {result.score:.4f})")
    #    print(result.payload["text"])
    best_page = search_results[0].payload.get("page_num", "Page inconnue")
    texts = "\n\n".join([point.payload.get("text", "Indisponible text") for point in search_results])
    return texts, best_page


def get_ollama_model():
    print("Parsing command-line arguments...")
    parser = argparse.ArgumentParser(description="Ollama Chat")
    parser.add_argument("--model", default="llama3", help="Ollama model to use (default: llama3)")
    # parser.add_argument("--model", default="tinyllama", help="Ollama model to use (default: tinyllama)")

    args = parser.parse_args()
    return args.model


def get_openai_client():
    print("Initializing Ollama API client...")
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="llama3")
    return client


def llm_answer(query, related_elements, best_page):
    ollama_model = get_ollama_model()
    client = get_openai_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt.format(query=query, related_elements=related_elements),
        },
    ]
    response = (
        client.chat.completions.create(
            model=ollama_model,
            messages=messages,
            max_tokens=2000,
        )
        .choices[0]
        .message.content
    )
    response += f"\n\nInformations found on page: {best_page}"
    return response


def rag_pipeline(query):
    qdrant_client = initialize_qdrant_client()
    related_elements, best_page = search_similar_text(query, collection_name, qdrant_client)
    answer = llm_answer(query, related_elements, best_page)
    return answer


if __name__ == "__main__":
    query = "Quels sont les trois plus grands États producteurs de poissons en Inde ?"
    print(rag_pipeline(query))
