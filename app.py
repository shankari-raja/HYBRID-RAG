from pathlib import Path

from hybrid_rag.parser.loader import load_directory

DATA_DIR = Path(__file__).parent / "data" / "raw"


def main():
    documents, flagged = load_directory(DATA_DIR)

    print(f"Loaded {len(documents)} documents")
    for doc in documents:
        print(f"  {doc.doc_id} ({len(doc.text)} characters)")

    print(f"Flagged {len(flagged)} files")
    for error in flagged:
        print(f"  {error}")

    
    print(documents[1].text)


if __name__ == "__main__":
    main()