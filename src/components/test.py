import fitz  # PyMuPDF
import re
import pprint

def extract_sections_from_pdf(file_path):
    # Open the PDF file
    doc = fitz.open(file_path)
    sections = {}

    # Regular expression to match sections like 1, 1.1, 2.1.3, 2.1.3.1, etc.
    section_pattern = re.compile(r'^\d+(\.\d+)*')

    current_section = None
    current_content = []

    # Iterate through each page
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()

        # Split the text into lines and search for sections
        for line in text.splitlines():
            if section_pattern.match(line.strip()):
                # If we are currently processing a section, save it
                if current_section is not None:
                    sections[current_section] = '\n'.join(current_content)
                
                # Start a new section
                current_section = line.strip()
                current_content = [current_section]
            else:
                if current_section is not None:
                    current_content.append(line)

    # Add the last section if any
    if current_section is not None:
        sections[current_section] = '\n'.join(current_content)

    return sections

# Example usage:
file_path = 'media/ISO-13485_medical_devices.pdf'
sections = extract_sections_from_pdf(file_path)

import json

print(json.dumps(sections, indent=4))
{
    "second": 456,
    "third": {
        "1": 1,
        "2": 2
    },
    "first": 123
}

# for section_title, section_content in sections.items():
#     print(f"{section_title}: {section_content}\n")