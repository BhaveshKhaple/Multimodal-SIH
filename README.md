# 📚 Multimodal Commercial RAG System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.35](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini 2.5 Flash](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-8E44AD.svg?logo=google&logoColor=white)](https://ai.google.dev/)
[![Sentence Transformers](https://img.shields.io/badge/SentenceTransformer-all--MiniLM--L6--v2-27AE60.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Cross-Encoder Reranker](https://img.shields.io/badge/CrossEncoder-ms--marco--MiniLM--L--6--v2-E67E22.svg)](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![SIH 2025](https://img.shields.io/badge/SIH-2025-orange.svg)](https://sih.gov.in/)

> An Enterprise-Grade, Multimodal Retrieval-Augmented Generation (RAG) Platform engineered for complex document QA, table-aware extraction, hybrid retrieval (Dense + Sparse BM25), Cross-Encoder reranking, voice-to-text/text-to-speech interaction, and automated RAG evaluation metrics.

---

## 📋 Table of Contents

- [✨ Core Capabilities](#-core-capabilities)
- [🏛️ System Architecture (HLD)](#️-system-architecture-hld)
  - [High-Level Design Overview](#high-level-design-overview)
  - [Layered System Design Diagram](#layered-system-design-diagram)
  - [Core Pipeline Data Flow](#core-pipeline-data-flow)
- [🔬 Low-Level Design (LLD)](#-low-level-design-lld)
  - [1. Ingestion & Document Processing Engine](#1-ingestion--document-processing-engine)
  - [2. Vector Indexing & Hybrid Search Engine](#2-vector-indexing--hybrid-search-engine)
  - [3. Reranking & Context Compression Engine](#3-reranking--context-compression-engine)
  - [4. LLM Generation & Answer Refinement Engine](#4-llm-generation--answer-refinement-engine)
  - [5. Voice I/O & Multimodal Processing Engine](#5-voice-io--multimodal-processing-engine)
  - [6. RAG Evaluation & Performance Benchmarking Suite](#6-rag-evaluation--performance-benchmarking-suite)
- [🔄 Interactive Process Flowcharts](#-interactive-process-flowcharts)
  - [End-to-End Multimodal Query Flowchart](#end-to-end-multimodal-query-flowchart)
  - [Table Detection, Extraction & Horizontal Stitching Pipeline](#table-detection-extraction--horizontal-stitching-pipeline)
  - [Hybrid Search & Cross-Encoder Reranking Sequence](#hybrid-search--cross-encoder-reranking-sequence)
  - [Voice Input & TTS Synthesis Pipeline](#voice-input--tts-synthesis-pipeline)
  - [Class & Component Architecture Diagram](#class--component-architecture-diagram)
- [📊 Evaluation Metrics & Mathematical Formulations](#-evaluation-metrics--mathematical-formulations)
- [📂 Project Directory Structure](#-project-directory-structure)
- [🚀 Quickstart & Setup Guide](#-quickstart--setup-guide)
- [🧪 Diagnostics & Testing](#-diagnostics--testing)
- [📄 License & Citation](#-license--citation)

---

## ✨ Core Capabilities

| Feature Category | Capability Description | Technical Implementation |
| :--- | :--- | :--- |
| **Document Processing** | High-fidelity extraction of PDF & TXT documents with automated Table of Contents (TOC) parsing & chapter/section tracking. | `PyPDF2`, Regex Structural Extractors, `langchain_text_splitters` |
| **Table-Aware RAG** | Autonomous table detection, confidence scoring, multi-column fuzzy alignment, and cross-chunk horizontal table stitching. | `parse_table_from_text()`, `stitch_horizontal_tables()`, `table_confidence_score()` |
| **Hybrid Retrieval** | Dual-pass retrieval fusing dense semantic vector similarity with sparse keyword matching. | `SentenceTransformer` (`all-MiniLM-L6-v2`) + `Rank-BM25` (`BM25Okapi`) |
| **Neural Reranking** | Cross-Encoder candidate re-scoring to eliminate retrieval noise and optimize context relevance before LLM generation. | `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| **Query & Context Optimization** | Query expansion/rewriting and LLM context compression to maximize prompt efficiency. | `rewrite_query()`, `compress_context()`, Google Gemini 2.5 Flash |
| **LLM Answer Generation** | Grounded factual synthesis with strict source page citations, customizable persona tone, and two-stage refinement. | `generate_answer_with_gemini()`, `refine_answer_with_gemini()` |
| **Map-Reduce Summarization** | Token-budgeted recursive chunk grouping & hierarchical summarization with persistent disk cache. | `iterative_summarize_chunks()`, `group_and_summarize()`, File Cache |
| **Voice Multimodality** | Real-time browser audio recording, asynchronous background Speech-to-Text, and optional Text-to-Speech synthesis. | `streamlit-webrtc`, `speech_recognition`, `google-cloud-texttospeech` |
| **Evaluation Framework** | Real-time computation of Retrieval Precision@K, Semantic Coherence, Context Utilization, and Answer Completeness. | `calculate_retrieval_metrics()`, `calculate_response_metrics()` |

---

## 🏛️ System Architecture (HLD)

### High-Level Design Overview

The Multimodal Commercial RAG system follows a decoupled, modular architecture designed for high scalability, accurate context retrieval, and low-latency interaction. The system is split into four distinct layers:

1. **User Interaction & Presentation Layer**: Web interface powered by Streamlit, incorporating audio streaming controls via WebRTC and interactive metrics visualization dashboards.
2. **Multimodal Processing & Ingestion Layer**: Handles raw document parsing (PDF/TXT), structural section matching, table recognition, text normalization, and audio queue thread management.
3. **Retrieval & Indexing Layer**: Features an in-memory vector store backed by 384-dimensional dense embeddings and sparse BM25 indexers, coupled with a Cross-Encoder reranker.
4. **LLM Orchestration & Intelligence Layer**: Interface with Google Gemini 2.5 Flash for query expansion, context compression, grounded answer synthesis, self-critique answer refinement, and map-reduce summarization.

---

### Layered System Design Diagram

```mermaid
graph TB
    subgraph UI_Layer ["📱 Presentation & UI Layer (Streamlit)"]
        A1[Document Upload Panel]
        A2[Interactive Chatbot Interface]
        A3[WebRTC Audio Input Controller]
        A4[Real-time Evaluation Metrics Dashboard]
    end

    subgraph Ingestion_Layer ["📄 Document & Voice Processing Layer"]
        B1[PDF & TXT Document Parser]
        B2[TOC & Structural Section Extractor]
        B3[Table Recognition & Horizontal Stitching Engine]
        B4[Recursive Character Text Splitter]
        B5[Async Voice Processing Queue & STT]
    end

    subgraph Retrieval_Layer ["🔍 Hybrid Retrieval & Reranking Layer"]
        C1["Dense Embeddings (SentenceTransformer: all-MiniLM-L6-v2)"]
        C2[InMemoryVectorStore Matrix]
        C3["Sparse Keyword Indexer (BM25Okapi)"]
        C4["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    end

    subgraph LLM_Layer ["🧠 LLM Orchestration Layer (Google Gemini 2.5 Flash)"]
        D1[Query Rewriter & Expander]
        D2[Context Compression Engine]
        D3[Grounded Answer Generator with Page Citations]
        D4[Human-Like Tone Refinement Engine]
        D5[Map-Reduce Iterative Summarizer]
    end

    subgraph Storage_Layer ["💾 Persistence & Cache Layer"]
        E1[Serialized Embeddings Storage .pkl]
        E2[Summary Disk Cache]
        E3[Answer Disk Cache]
    end

    %% Flow Connections
    A1 --> B1
    A3 --> B5
    B1 --> B2 --> B3 --> B4
    B4 --> C1 --> C2
    B4 --> C3
    C2 & C3 --> C4
    A2 --> D1
    D1 --> C4
    C4 --> D2 --> D3 --> D4 --> A2
    D4 --> A4
    C2 <--> E1
    D5 <--> E2 & E3
```

---

### Core Pipeline Data Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant DocProc as Document Processor
    participant HybridEngine as Hybrid Search & Reranker
    participant Gemini as Google Gemini 2.5 Flash
    participant TTS as Speech Synthesizer

    User->>UI: Upload Document (PDF/TXT) or Speak Question
    alt Document Upload
        UI->>DocProc: Process Document & Extract Metadata
        DocProc->>DocProc: Extract TOC, Sections, Tables & Chunk
        DocProc->>HybridEngine: Generate Embeddings & Index BM25
        HybridEngine-->>UI: Vector Store Ready
    else Voice Input
        UI->>DocProc: Capture Audio Stream (WebRTC)
        DocProc->>DocProc: Convert Audio to Text via SpeechRecognition
        DocProc-->>UI: Populate User Query Input
    end

    User->>UI: Submit Natural Language Query
    UI->>Gemini: Rewrite & Expand Query
    Gemini-->>UI: Return Expanded Query
    UI->>HybridEngine: Execute Hybrid Search (Dense + Sparse)
    HybridEngine-->>HybridEngine: Fuse Candidates & Apply Cross-Encoder Reranking
    HybridEngine-->>UI: Return Top Reranked Chunks
    UI->>Gemini: Synthesize Answer with Strict Page Citations
    Gemini-->>UI: Return Grounded Structured Answer
    UI->>Gemini: Refine Answer for Conversational Natural Tone
    Gemini-->>UI: Final Refined Response
    opt Text to Speech Enabled
        UI->>TTS: Synthesize Audio Response
        TTS-->>UI: Play Audio Output
    end
    UI-->>User: Display Answer, Citations, Source Chunks & Metrics
```

---

## 🔬 Low-Level Design (LLD)

### 1. Ingestion & Document Processing Engine

#### Module: `utils.py` / Document Loaders

* **`load_document(file_path: str)`**:
  * **Input**: Absolute path to `.pdf` or `.txt` file.
  * **Output**: `(full_text, structured_pages, toc_data, error)`.
  * **Logic**: Uses `PyPDF2.PdfReader` to extract per-page text, checks for encryption, applies regex heuristics to locate explicit or implicit Table of Contents (TOC) entries up to page 15, and builds page structure mappings. Normalized using `normalize_text()`.

* **`extract_pdf_structure(pages_text: list)`**:
  * Scans page lines with compiled regex pattern `^(\d+)\s+(.+)` (Chapters) and `^(\d+\.\d+)\s+(.+)` (Sections) to attach section metadata to each page.

* **`parse_table_from_text(text: str)`**:
  * Automatically detects matrix delimiters (`|`, `\t`, double spaces).
  * Handles multi-line headers and fills merged vertical cells downwards.

* **`stitch_horizontal_tables(table_chunks: list)`**:
  * Identifies split tables across consecutive page/section boundaries.
  * Performs fuzzy header matching (`difflib.SequenceMatcher`) to merge column headers and horizontally align rows across chunks.

* **`chunk_document(...)`**:
  * Utilizes `langchain_text_splitters.RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", " ", ""]`.
  * Embeds SHA-256 chunk IDs (`hashlib.sha256`) and attaches rich metadata: `page_number`, `chapter_title`, `section_heading`, `is_table_chunk`, `table_data`, and `table_headers`.

---

### 2. Vector Indexing & Hybrid Search Engine

#### Class: `InMemoryVectorStore`

* **Attributes**:
  * `chunks_data: List[Dict]` — List of chunk dictionaries containing text and metadata.
  * `embeddings_matrix: np.ndarray` — 2D NumPy matrix storing 384-dimensional vectors.
* **Methods**:
  * `add_vectors(embeddings_data: List[Dict])`: Stacks new normalized embeddings onto `embeddings_matrix`.
  * `search(query_embedding: np.ndarray, k: int)`: Computes matrix cosine similarity via `sklearn.metrics.pairwise.cosine_similarity` and returns top-$k$ indices sorted in descending order.

#### Module: `hybrid_search(...)` & `keyword_search(...)`

* **`keyword_search(query, chunks, k)`**: Tokenizes query and corpus using regex word matching, then scores chunks using `rank_bm25.BM25Okapi`.
* **`hybrid_search(query, vector_store, chunks, embedding_model, k_semantic, k_keyword)`**:
  * Dual-retrieval pipeline executing dense vector similarity search and sparse BM25 search in parallel.
  * Combines candidate sets and deduplicates based on `chunk_id` to form a candidate pool of up to 50 chunks.

---

### 3. Reranking & Context Compression Engine

* **`rerank_chunks(query: str, chunks_to_rerank: list, top_k_reranked: int = 7)`**:
  * Instantiates Cross-Encoder model `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  * Constructs `(query, chunk_content)` pairs and passes them through the neural re-scorer to calculate deep cross-attention similarity scores, returning top 7 chunks.

* **`rewrite_query(user_query: str)`**:
  * Passes query to Google Gemini 2.5 Flash to clarify intent, expand technical acronyms, and insert domain-specific keywords prior to retrieval.

* **`compress_context(context_text: str, query: str)`**:
  * Condenses long retrieved contexts by removing non-essential text while retaining explicit facts, table rows, and page numbers.

---

### 4. LLM Generation & Answer Refinement Engine

* **`generate_answer_with_gemini(query, context_chunks, query_embedding, all_chunks)`**:
  * Formulates a highly constrained prompt enforcing 23 strict directives:
    1. Direct opening without filler phrases.
    2. Strict grounding solely in provided `Document Context`.
    3. Inline page citations `(p. X)` after every statement.
    4. Markdown table formatting for tabular queries.
    5. Formatted numbered steps for procedural queries.
  * Executes query over model `gemini-2.5-flash`.

* **`refine_answer_with_gemini(answer: str)`**:
  * A second-stage LLM transformation pass converting technical outputs into warm, conversational, human-like explanations without sacrificing factual accuracy or citations.

* **`iterative_summarize_chunks(...)` & `group_and_summarize(...)`**:
  * Implements a token-aware Map-Reduce algorithm. Divides text chunks into token-budgeted groups ($\le 6000$ tokens estimated via `tiktoken`), generates partial summaries, and recursively reduces them into a final consolidated summary.

---

### 5. Voice I/O & Multimodal Processing Engine

#### Module: `voice_utils.py`

* **Background Worker Thread**: `speech_to_text_processor()`
  * Listens to incoming PCM audio chunks from an asynchronous thread-safe queue (`audio_queue`).
  * Uses `speech_recognition.Recognizer` with dynamic energy thresholds to transcribe speech to text every 2 seconds.
* **Audio Capture Stream**: Uses `streamlit_webrtc.webrtc_streamer` in `recv_only` mode for low-latency browser audio stream capturing.
* **Text-to-Speech (TTS)**: Uses `google.cloud.texttospeech.TextToSpeechClient` to synthesize response audio into MP3 format.

---

### 6. RAG Evaluation & Performance Benchmarking Suite

#### Module: `utils.py` Evaluation Functions

Calculates mathematical metrics across three dimensions:

1. **Retrieval Metrics** (`calculate_retrieval_metrics`):
   * Average, Maximum, Minimum, and Standard Deviation of Cosine Similarities.
   * **Retrieval Accuracy**: Ratio of retrieved chunks meeting threshold $\theta \ge 0.5$.
   * **Precision@K**: Fraction of relevant chunks in top-$K$ returned results.
   * **Semantic Coherence**: Weighted composite score combining query-chunk similarity ($70\%$) and inter-chunk pair similarity ($30\%$).

2. **Response Metrics** (`calculate_response_metrics`):
   * **Response Accuracy**: Term coverage ratio of query keywords found in generated output.
   * **Context Utilization**: Percentage of retrieved chunks whose key phrases are cited or referenced in the response.
   * **Answer Completeness**: Evaluates length, structural indicators, and logical transitions.

3. **System Health Metrics** (`calculate_overall_system_accuracy`):
   * Evaluates overall data quality, embedding coverage, chunk size distribution (ideal range 200–800 characters), and historical query accuracy.

---

## 🔄 Interactive Process Flowcharts

### End-to-End Multimodal Query Flowchart

```mermaid
flowchart TD
    Start([User Initiates Request]) --> InputType{Input Mode?}
    
    %% Voice Branch
    InputType -- Voice Stream --> WebRTC[Capture Audio via WebRTC]
    WebRTC --> STTThread[speech_to_text_processor Thread]
    STTThread --> Recognizer[SpeechRecognition Engine]
    Recognizer --> TranscribedText[Transcribed Query Text]
    TranscribedText --> QueryRewrite
    
    %% Text Branch
    InputType -- Text Input --> UserQuery[User Enters Query]
    UserQuery --> QueryRewrite

    %% Query Expansion
    QueryRewrite[Gemini 2.5 Flash Query Rewriter] --> ExpandedQuery[Expanded & Disambiguated Query]

    %% Hybrid Search
    ExpandedQuery --> DenseSearch[Dense Vector Search: SentenceTransformer]
    ExpandedQuery --> SparseSearch[Sparse Keyword Search: BM25Okapi]
    DenseSearch --> CandidatePool[Candidate Pool: Top 50 Chunks]
    SparseSearch --> CandidatePool

    %% Reranking
    CandidatePool --> CrossEncoder["Neural Reranker: CrossEncoder (ms-marco)"]
    CrossEncoder --> TopKChunks[Top 7 High-Relevance Chunks]

    %% Table & Context Processing
    TopKChunks --> TableCheck{Contains Tables?}
    TableCheck -- Yes --> TableStitch[stitch_horizontal_tables]
    TableCheck -- No --> ContextCompress[compress_context]
    TableStitch --> ContextCompress

    %% Generation Pass 1
    ContextCompress --> GeminiGen["Stage 1: Gemini 2.5 Flash Synthesis (Cited & Grounded)"]
    GeminiGen --> DraftAnswer[Draft Answer with Page Citations]

    %% Generation Pass 2
    DraftAnswer --> GeminiRefine["Stage 2: Gemini 2.5 Flash Human Refinement"]
    GeminiRefine --> FinalAnswer[Final Natural Language Response]

    %% Audio & Metrics Output
    FinalAnswer --> OutputDisplay[Display Response & Source Citations]
    FinalAnswer --> MetricsEval[Compute Precision@K, Coherence & Utilization]
    MetricsEval --> MetricsDashboard[Render Performance Metrics]

    opt TTS Synthesis
        FinalAnswer --> CloudTTS[Google Cloud Text-to-Speech]
        CloudTTS --> AudioPlayback[Play Audio Output]
    end
```

---

### Table Detection, Extraction & Horizontal Stitching Pipeline

```mermaid
flowchart LR
    A[Raw Document Text Chunk] --> B{Table Heuristic Check}
    B -- Short lines > 50% OR Delimiters > 2 --> C[Flag as is_table_chunk=True]
    B -- Multi-column text --> C
    C --> D[parse_table_from_text]
    D --> E[Extract Header & Row Arrays]
    E --> F[Scan Subsequent Chunks on Same Page/Section]
    F --> G{Fuzzy Header Match & Row Count Match?}
    G -- Match Ratio >= 0.7 --> H[stitch_horizontal_tables: Merge Headers & Pad Rows]
    G -- Continuation Keyword Found --> H
    H --> I[Compute table_confidence_score]
    I --> J[Render Highlighted Markdown Table]
```

---

### Hybrid Search & Cross-Encoder Reranking Sequence

```mermaid
graph TD
    Q[User Query] --> E[SentenceTransformer Encoder]
    Q --> BM25[BM25Okapi Tokenizer]
    
    E -->|Query Vector 384-d| VS[(InMemoryVectorStore Matrix)]
    BM25 -->|Token Matches| BMIndex[(BM25 Corpus Index)]

    VS -->|Top 10 Vector Results| Merger{Deduplication & Union}
    BMIndex -->|Top 10 Keyword Results| Merger

    Merger -->|Candidate Pool: N <= 50| CE[Cross-Encoder Reranker]
    CE -->|Query-Chunk Pair Inference| Scores[Relevance Score Matrix]
    Scores -->|Sort Descending| Filter[Top K = 7 Chunks]
    Filter --> Prompt[Construct Gemini Context Prompt]
```

---

### Voice Input & TTS Synthesis Pipeline

```mermaid
stateDiagram-v2
    [*] --> Idle: Application Started
    Idle --> Listening: User Clicks Microphones Toggle
    Listening --> AudioBuffering: WebRTC Captures Audio Stream
    AudioBuffering --> QueueProcessing: Push PCM Chunk to audio_queue
    QueueProcessing --> SpeechRecognition: Background STT Worker
    SpeechRecognition --> QueryPopulated: Recognized Text Pushed to UI
    QueryPopulated --> ProcessingRAG: Submit RAG Query
    ProcessingRAG --> AnswerReady: Grounded Answer Generated
    AnswerReady --> TTSPlayback: Trigger Text-to-Speech
    TTSPlayback --> Idle: Audio Completed
```

---

### Class & Component Architecture Diagram

```mermaid
classDiagram
    class InMemoryVectorStore {
        +list chunks_data
        +ndarray embeddings_matrix
        +add_vectors(embeddings_data)
        +search(query_embedding, k) List~Dict~
    }

    class DocumentProcessor {
        +load_document(file_path) Tuple
        +extract_pdf_structure(pages_text) List
        +parse_table_from_text(text) Tuple
        +stitch_horizontal_tables(table_chunks) List
        +chunk_document(text, doc_id, filename) List
    }

    class HybridRetriever {
        +keyword_search(query, chunks, k) List
        +hybrid_search(query, vector_store, chunks, model) List
        +rerank_chunks(query, candidate_chunks, top_k) List
    }

    class GeminiEngine {
        +rewrite_query(user_query) String
        +compress_context(context_text, query) String
        +generate_answer_with_gemini(query, context_chunks) String
        +refine_answer_with_gemini(answer) String
        +iterative_summarize_chunks(chunks, query) String
    }

    class MetricsEvaluator {
        +calculate_retrieval_metrics(query, chunks, query_vec) Dict
        +calculate_response_metrics(response, query, chunks) Dict
        +calculate_overall_system_accuracy(vector_store) Dict
    }

    class VoiceProcessor {
        +speech_to_text_processor()
        +synthesize_speech(text) Bytes
        +play_audio(file_path)
    }

    DocumentProcessor ..> InMemoryVectorStore : Populates Embeddings
    HybridRetriever ..> InMemoryVectorStore : Searches Vectors
    HybridRetriever ..> GeminiEngine : Passes Reranked Chunks
    GeminiEngine ..> MetricsEvaluator : Passes Response for Scoring
    VoiceProcessor ..> GeminiEngine : Sends Transcribed Queries
```

---

## 📊 Evaluation Metrics & Mathematical Formulations

The platform incorporates rigorous mathematical scoring methods to benchmark RAG performance continuously:

### 1. Vector Cosine Similarity
Calculates semantic closeness between query embedding vector $\mathbf{q}$ and chunk vector $\mathbf{c}$:

$$\text{CosineSim}(\mathbf{q}, \mathbf{c}) = \frac{\mathbf{q} \cdot \mathbf{c}}{\|\mathbf{q}\|_2 \|\mathbf{c}\|_2} = \frac{\sum_{i=1}^d q_i c_i}{\sqrt{\sum_{i=1}^d q_i^2} \sqrt{\sum_{i=1}^d c_i^2}}$$

### 2. BM25 Okapi Keyword Relevance
Calculates word occurrence relevance for term $q_i$ in document chunk $D$:

$$\text{Score}(D, Q) = \sum_{i=1}^n \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where $k_1 = 1.5$, $b = 0.75$, and $\text{avgdl}$ is the average chunk document length.

### 3. Retrieval Precision@K & Accuracy
Given retrieved chunks $C_1, C_2, \dots, C_K$ with similarity scores $s_i = \text{CosineSim}(\mathbf{q}, \mathbf{c}_i)$ and relevance threshold $\theta = 0.5$:

$$\text{Precision}@K = \frac{\sum_{i=1}^K \mathbb{I}(s_i \ge \theta)}{K}$$

$$\text{Retrieval Accuracy} = \frac{\text{Count}(s_i \ge \theta)}{K}$$

### 4. Semantic Coherence Score
Combines average query-chunk similarity with inter-chunk coherence to quantify context unity:

$$\text{Semantic Coherence} = 0.7 \cdot \left( \frac{1}{K} \sum_{i=1}^K s_i \right) + 0.3 \cdot \left( \frac{2}{K(K-1)} \sum_{i=1}^{K-1} \sum_{j=i+1}^K \text{CosineSim}(\mathbf{c}_i, \mathbf{c}_j) \right)$$

---

## 📂 Project Directory Structure

```directory
RAG-commercial/
├── app.py                  # Main Streamlit web application interface
├── utils.py                # Core RAG functions (Ingestion, Hybrid Search, Gemini, Metrics)
├── voice_utils.py          # Voice recognition thread queue, STT, and Google Cloud TTS
├── test_setup.py           # Self-diagnostic suite for environment, APIs, and models
├── requirements.txt        # Python dependency manifest
├── .env.example            # Environment variables configuration template
├── README.md               # System design, architecture, LLD, HLD, and documentation
├── data/                   # Default workspace directory for input documents
├── embeddings/             # Serialized vector storage directory (.pkl files)
├── summaries/              # Persistent disk cache for chapter/section summaries
└── temp/                   # Temporary file cache for voice audio and uploads
```

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites

* Python **3.10** or higher installed.
* A valid **Google Gemini API Key** (obtainable from [Google AI Studio](https://aistudio.google.com/)).

### 2. Repository Cloning & Environment Setup

```bash
# Clone the target repository
git clone https://github.com/BhaveshKhaple/Multimodal-SIH.git
cd Multimodal-SIH

# Create virtual environment
python -m venv myenv

# Activate virtual environment
# Windows:
myenv\Scripts\activate
# Linux/macOS:
source myenv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration

Create a `.env` file in the root directory (or copy from `.env.example`):

```bash
cp .env.example .env
```

Edit `.env` to supply your API key:

```env
GOOGLE_API_KEY=AIzaSy...YourKeyHere
GEMINI_API_KEY=AIzaSy...YourKeyHere
GOOGLE_APPLICATION_CREDENTIALS=global-student-465106-s0-bfb5c75f4e53.json
```

---

### 4. Running the Application

Launch the Streamlit interface:

```bash
streamlit run app.py
```

The application will be accessible in your web browser at `http://localhost:8501`.

---

## 🧪 Diagnostics & Testing

Run the included automated self-diagnostic script to verify all core dependencies, API configurations, embedding models, and rerankers prior to deployment:

```bash
python test_setup.py
```

**Expected Diagnostic Output:**

```text
==================================================
Running RAG Prototype Setup Tests
==================================================
✅ Environment File: FOUND (.env file present)
✅ API Key Check: GEMINI_API_KEY / GOOGLE_API_KEY configured
✅ Dependency Check: Streamlit, PyPDF2, SentenceTransformers, Rank-BM25, PyTorch loaded
✅ Gemini API Connection: SUCCESS (Response received from gemini-2.5-flash)
✅ Embedding Model Load: SUCCESS (all-MiniLM-L6-v2 vector dimension = 384)
✅ CrossEncoder Reranker Load: SUCCESS (ms-marco-MiniLM-L-6-v2 ready)
==================================================
🎉 ALL TESTS PASSED! System is ready for production.
==================================================
```

---

## 📄 License & Citation

This project is licensed under the **MIT License**.

```text
MIT License

Copyright (c) 2024-2026 RAG Prototype / Multimodal SIH Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

<p align="center">
  <b>Built for Smart India Hackathon (SIH) 2025</b> • Powered by Google Gemini 2.5 Flash & Open-Source AI
</p>