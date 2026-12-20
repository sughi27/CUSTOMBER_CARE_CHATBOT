
from hybrid_retrieval import retrieve

print("\n===== CUSTOMER SUPPORT CHATBOT =====")
print("Welcome! How can I help you today?")
print("Type 'exit' to close.")

while True:

    query = input("\nYou: ").strip()

    if query.lower() == "exit":
        print("\nChatbot: Thank you for contacting us!")
        break

    if not query:
        print("\nChatbot: Please enter your question.")
        continue

    # Hybrid retrieval
    results, chunks, similarity_scores = retrieve(query)

    if not results:
        print("\nChatbot: Sorry, I couldn't find a relevant answer.")
        continue

    # Get best matching chunk
    best_index, rrf_score = results[0]

    similarity = similarity_scores.get(best_index, 0)

    # Relevance filtering
    threshold = 0.35

    if similarity >= threshold:

        best_chunk = chunks[best_index]

        if "Answer:" in best_chunk:
            answer = best_chunk.split("Answer:", 1)[1].strip()
            print("\nChatbot:", answer)

        else:
            print("\nChatbot: Sorry, I couldn't find a relevant answer.")

    else:
        print(
            "\nChatbot: Sorry, I couldn't find a relevant answer "
            "in our customer support knowledge base."
        )
