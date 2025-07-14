# RAG Prototype

A document Q&A system that implements Retrieval-Augmented Generation (RAG) to provide accurate, context-grounded answers from uploaded documents.

## Features

- Upload PDF and TXT documents
- Generate and manage document embeddings
- Hybrid search combining semantic and keyword matching
- Voice-to-text input for hands-free interaction
- Context-aware answers with source citations
- Chapter and section summarization

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/rag_prototype.git
cd rag_prototype

# Install dependencies
pip install -r requirements.txt

# Create .env file with your Google API key
echo "GOOGLE_API_KEY=your_api_key_here" > .env
```

## Usage

```bash
# Run the application
streamlit run app.py
```

## Testing

```bash
# Run tests to verify setup
python test_setup.py
```

## License

MIT