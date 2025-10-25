collection_name = "my_rag_collection"

get_welcome = """Welcome to your local Rag Assistant!"""

system_prompt = """You are an AI language model that provides accurate and concise answers to user queries."""

user_prompt = """
Please try to answer the following question using only the pertinent related elements.
Don't mention in your answer that you based your answer on the "related elements".
If the answer is not in the related elements, say that you don't have enough information to answer the question.

question : {query}

Related elements:

{related_elements}
"""
