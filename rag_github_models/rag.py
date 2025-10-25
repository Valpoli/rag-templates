from ingestion import emb_text, initialize_openai_client, initialize_qdrant_client, load_env_variables
from prompts import collection_name, system_prompt, user_prompt


def search_similar_text(query_text, collection_name, qdrant_client, openai_client, top_k=3):
    query_embedding = emb_text(openai_client, query_text)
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


def llm_answer(query, related_elements, best_page, openai_client):
    message = (
        openai_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt.format(query=query, related_elements=related_elements),
                },
            ],
            model="gpt-4o-mini",
            temperature=1,
            max_tokens=4096,
            top_p=1,
        )
        .choices[0]
        .message.content
    )
    message += f"\n\nInformations founded on page: {best_page}"
    return message


def rag_pipeline(query):
    github_token = load_env_variables()
    openai_client = initialize_openai_client(github_token)
    qdrant_client = initialize_qdrant_client()
    related_elements, best_page = search_similar_text(query, collection_name, qdrant_client, openai_client)
    answer = llm_answer(query, related_elements, best_page, openai_client)
    return answer


if __name__ == "__main__":
    query = "Quels sont les trois plus grands États producteurs de poissons en Inde ?"
    print(rag_pipeline(query))
