
import re

# Read cleaned text
with open("data/cleaned_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Remove document title and dataset note
text = re.sub(
    r"^.*?1\.\s*Orders",
    "1. Orders",
    text,
    count=1,
    flags=re.DOTALL
)

text = re.split(r"Dataset note:", text)[0]

# Identify question-answer pairs
question_pattern = (
    r"How can I .*?\?|"
    r"How do I .*?\?|"
    r"How long .*?\?|"
    r"What should I .*?\?|"
    r"What if .*?\?|"
    r"What condition .*?\?|"
    r"Which .*?\?|"
    r"Can I .*?\?|"
    r"When will I .*?\?|"
    r"Will I .*?\?"
)

matches = list(re.finditer(question_pattern, text))

qa_pairs = []

for i, match in enumerate(matches):

    question = match.group().strip()

    start = match.end()

    if i + 1 < len(matches):
        end = matches[i + 1].start()
    else:
        end = len(text)

    answer = text[start:end].strip()

    # Remove section headings from answers
    answer = re.sub(
        r"\b[2-7]\.\s*(?:Payments|Delivery and Shipping|Returns|Refunds|Order Cancellation|Frequently Asked Questions)\b",
        "",
        answer
    )

    # Clean extra spaces
    answer = re.sub(r"\s+", " ", answer).strip()

    if answer:
        qa_pairs.append({
            "question": question,
            "answer": answer
        })

# Create one Q&A per chunk
chunks = []

for qa in qa_pairs:

    chunk = (
        f"Question: {qa['question']}\n"
        f"Answer: {qa['answer']}"
    )

    chunks.append(chunk)

# Display chunks
print("Total Q&A Pairs:", len(qa_pairs))
print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i + 1}:")
    print(chunk)

# Save chunks
with open("data/chunks.txt", "w", encoding="utf-8") as file:

    for i, chunk in enumerate(chunks):

        file.write(f"\n--- Chunk {i + 1} ---\n")
        file.write(chunk + "\n")

print("\nQ&A-based Chunking Completed!")
