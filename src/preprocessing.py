import re

# Read extracted text
with open("data/extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Remove extra spaces
text = re.sub(r"[ \t]+", " ", text)

# Remove unnecessary blank lines
text = re.sub(r"\n\s*\n+", "\n", text)

# Remove leading and trailing spaces
text = text.strip()

# Save cleaned text
with open("data/cleaned_text.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("Preprocessing completed!")
print("Original characters:", len(open(
    "data/extracted_text.txt", encoding="utf-8"
).read()))
print("Cleaned characters:", len(text))