"""
Script to upload existing PDFs from media directory to the RAG API
"""
import requests
from pathlib import Path
import time

# API endpoint
API_URL = "http://localhost:8080"

def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_URL}/status")
        if response.status_code == 200:
            data = response.json()
            print(f"✓ API is healthy")
            print(f"  - Documents in DB: {data['document_count']}")
            return True
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to API. Make sure it's running on port 8080")
        return False
    return False

def upload_pdf(filepath):
    """Upload a PDF to the RAG API"""
    if not filepath.exists():
        print(f"✗ File not found: {filepath}")
        return False

    print(f"\nUploading {filepath.name}...")
    try:
        with open(filepath, 'rb') as f:
            files = {'file': (filepath.name, f, 'application/pdf')}
            response = requests.post(f"{API_URL}/upload", files=files, timeout=120)

        if response.status_code == 200:
            data = response.json()
            print(f"✓ Upload successful!")
            print(f"  - Pages processed: {data['pages_processed']}")
            print(f"  - Chunks added: {data['chunks_added']}")
            return True
        else:
            print(f"✗ Upload failed: HTTP {response.status_code}")
            print(f"  Response: {response.text}")
            return False
    except Exception as e:
        print(f"✗ Error uploading {filepath.name}: {e}")
        return False

def main():
    print("=" * 80)
    print("UPLOAD EXISTING PDFs TO RAG API")
    print("=" * 80)

    # Check API health
    if not check_api_health():
        return

    # Find all PDFs in media directory
    media_dir = Path("media")
    pdf_files = list(media_dir.glob("*.pdf"))

    if not pdf_files:
        print("\n✗ No PDF files found in media/ directory")
        return

    print(f"\nFound {len(pdf_files)} PDF file(s) in media/ directory:")
    for pdf in pdf_files:
        print(f"  - {pdf.name} ({pdf.stat().st_size / 1024:.1f} KB)")

    successful_uploads = 0

    for pdf_file in pdf_files:
        try:
            if upload_pdf(pdf_file):
                successful_uploads += 1
            time.sleep(2)  # Pause between uploads
        except Exception as e:
            print(f"✗ Error processing {pdf_file.name}: {e}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully uploaded: {successful_uploads}/{len(pdf_files)} documents")

    # Final status check
    print("\nFinal API status:")
    check_api_health()

if __name__ == "__main__":
    main()
