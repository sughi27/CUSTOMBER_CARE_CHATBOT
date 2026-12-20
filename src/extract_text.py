from pypdf import PdfReader

pdf_path = "C:/Users/sugap/Downloads/customer_support_knowledge_base.pdf"

reader = PdfReader(pdf_path)

all_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        all_text += text + "\n"

print("Total Pages:", len(reader.pages))
print("Total Characters:", len(all_text))

with open("data/extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(all_text)

print("Full text saved successfully!")