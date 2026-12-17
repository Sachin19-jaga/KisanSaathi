\# KisanSaathi 🌾

\### Tamil-English Multilingual AI Assistant for Government Schemes



KisanSaathi is a multilingual Retrieval-Augmented Generation (RAG) assistant designed to help users understand government schemes and public-service documents in \*\*Tamil and English\*\*.



It combines Hybrid Retrieval, GraphRAG, semantic search, keyword search, and cross-encoder reranking to retrieve relevant information from government documents and generate context-aware answers with supporting sources.



\---



\## 🚀 Key Features



\- \*\*Tamil and English Support:\*\* Ask questions in Tamil or English.

\- \*\*Retrieval-Augmented Generation (RAG):\*\* Generates answers grounded in retrieved documents.

\- \*\*Hybrid Search:\*\* Combines vector similarity search and BM25 keyword retrieval.

\- \*\*Cross-Encoder Reranking:\*\* Reorders retrieved passages to improve relevance.

\- \*\*GraphRAG:\*\* Uses Neo4j knowledge graphs to identify relationships between government schemes, eligibility requirements, benefits, and required documents.

\- \*\*Source Attribution:\*\* Provides document-based evidence for answers.

\- \*\*PDF Ingestion:\*\* Supports PDF, scanned PDF, TXT, and Markdown documents.

\- \*\*Tamil OCR:\*\* Uses Tesseract OCR with Tamil and English language support.

\- \*\*Interactive Web Interface:\*\* React-based interface with Tamil and English language options.

\- \*\*Docker Support:\*\* Runs the application and supporting services using Docker Compose.



\---



\## 🏗️ System Architecture



```text

&#x20;                 User

&#x20;                  |

&#x20;                  v

&#x20;         React Web Interface

&#x20;                  |

&#x20;                  v

&#x20;             FastAPI

&#x20;                  |

&#x20;                  v

&#x20;          Query Processing

&#x20;                  |

&#x20;         +--------+--------+

&#x20;         |                 |

&#x20;         v                 v

&#x20;    Vector Search      BM25 Search

&#x20;    (ChromaDB)         (Keyword)

&#x20;         |                 |

&#x20;         +--------+--------+

&#x20;                  |

&#x20;                  v

&#x20;            Hybrid Retrieval

&#x20;                  |

&#x20;                  v

&#x20;         Cross-Encoder Reranker

&#x20;                  |

&#x20;                  v

&#x20;           GraphRAG Layer

&#x20;              (Neo4j)

&#x20;                  |

&#x20;                  v

&#x20;          Context Construction

&#x20;                  |

&#x20;                  v

&#x20;         Ollama / Qwen 2.5

&#x20;                  |

&#x20;                  v

&#x20;       Grounded Answer + Sources

```



\---



\## 🛠️ Technology Stack



| Component | Technology |

|---|---|

| Backend | Python, FastAPI |

| Frontend | React, JavaScript |

| Embeddings | BAAI/bge-m3 |

| Vector Database | ChromaDB |

| Keyword Retrieval | BM25 |

| Reranking | BAAI/bge-reranker-v2-m3 |

| Knowledge Graph | Neo4j |

| LLM | Qwen 2.5 3B |

| LLM Runtime | Ollama |

| OCR | Tesseract |

| Speech Processing | Faster-Whisper |

| Containerization | Docker, Docker Compose |



\---



\## 🔍 Retrieval Pipeline



KisanSaathi uses multiple retrieval strategies:



1\. \*\*Vector Retrieval:\*\* Finds semantically similar document chunks using BGE-M3 embeddings.

2\. \*\*Keyword Retrieval:\*\* Uses BM25 to identify relevant keyword matches.

3\. \*\*Hybrid Retrieval:\*\* Combines vector and keyword search results.

4\. \*\*Reranking:\*\* Uses a cross-encoder to improve the ordering of retrieved passages.

5\. \*\*Graph Retrieval:\*\* Uses Neo4j relationships to retrieve scheme-specific facts and supporting evidence.

6\. \*\*Answer Generation:\*\* Passes retrieved context to Qwen 2.5 through Ollama to generate an answer.



Graph retrieval includes a hybrid fallback when relevant graph information is unavailable.



\---



\## 🧠 Knowledge Graph



The Neo4j knowledge graph represents relationships between government schemes and their information.



Current relationship types include:



\- `REQUIRES\_DOC`

\- `REQUIRES\_ELIGIBILITY`

\- `OFFERS`

\- `ADMINISTERED\_BY`

\- `TARGETS`



Each extracted graph fact is associated with supporting document evidence, including document identifiers and page information.



\---



\## 📊 Retrieval Evaluation



The project evaluates retrieval performance using a dataset of 25 answerable questions.



| Metric | Hybrid Reranking | Hybrid + Graph |

|---|---:|---:|

| Hit@1 | 0.800 | 0.800 |

| Hit@5 | 1.000 | 1.000 |

| Recall@5 | 0.960 | 0.960 |

| MRR | 0.887 | 0.887 |

| NDCG@5 | 0.886 | 0.881 |

| Execution Time (seconds) | 19.136 | 18.042 |



\*\*Evaluation observation:\*\* Hybrid + Graph matched the main retrieval metrics of hybrid reranking on this evaluation set. GraphRAG adds scheme-scoped retrieval and explainable graph relationships, but did not demonstrate a retrieval-accuracy improvement in this experiment.



The evaluation dataset is limited, so these results should not be interpreted as proof of general performance.



\---



\## ⚙️ Installation and Setup



\### Prerequisites



Install the following tools:



\- Python 3.11+

\- Node.js 18+

\- Git

\- Docker Desktop

\- Ollama



\### 1. Clone the Repository



```bash

git clone https://github.com/Sachin19-jaga/KisanSaathi.git

cd KisanSaathi

```



\### 2. Configure Environment Variables



Create your local environment file:



```bash

copy .env.example .env

```



Update the required environment variables in `.env`.



Use your own secure Neo4j password and configure any optional API credentials locally. Never commit `.env` to GitHub.



\### 3. Download the LLM



Install Ollama and download the Qwen model:



```bash

ollama pull qwen2.5:3b

```



Make sure Ollama is running on your host machine.



\### 4. Start the Application



Build and start the services:



```bash

docker compose up -d --build

```



Check the running containers:



```bash

docker compose ps

```



\### 5. Access the Application



| Service | URL |

|---|---|

| Web Application | http://localhost:8000/app/ |

| API Health Check | http://localhost:8000/health |

| FastAPI Documentation | http://localhost:8000/docs |



\---



\## 📂 Project Structure



```text

KisanSaathi/

│

├── api/                 # FastAPI endpoints and UI routes

├── frontend/            # React web application

├── ingestion/           # Document parsing, cleaning and OCR

├── retrieval/            # Vector, BM25 and hybrid retrieval

├── graph/                # Knowledge graph extraction and processing

├── generation/           # Answer generation and attribution

├── speech/               # Speech processing components

├── eval/                 # Evaluation scripts and test cases

├── scripts/              # Project setup and utility scripts

├── docs/                 # Phase documentation

│

├── Dockerfile

├── docker-compose.yml

├── requirements.txt

├── config.py

├── Makefile

├── .env.example

└── README.md

```



\---



\## 📄 Document Ingestion



The ingestion pipeline supports:



\- Text-based PDF documents

\- Scanned PDF documents

\- TXT files

\- Markdown files



Processing includes:



1\. Document parsing

2\. OCR for scanned pages

3\. Text cleaning and Unicode normalization

4\. Language identification

5\. Chunking with overlapping context

6\. Metadata preservation, including page numbers and document identifiers



Processed chunks are used to build the retrieval index.



\*\*Note:\*\* Government documents and generated datasets are not included in this public repository. Add documents that you are authorized to use to the local data directory.



\---



\## 🧪 Testing



The project includes automated tests covering:



\- Document ingestion

\- Retrieval functionality

\- RAG evaluation

\- Graph relationships

\- GraphRAG retrieval

\- Source attribution

\- API health

\- UI API functionality



\---



\## 🔮 Future Enhancements



\- Expand the government document collection.

\- Improve Tamil answer quality and evaluation coverage.

\- Add voice-based question answering.

\- Improve source-level citation verification.

\- Add automated government document update monitoring.

\- Expand GraphRAG coverage to additional government schemes.

\- Improve answer-quality and unanswerable-question evaluation.



\---



\## 👨‍💻 Author



\*\*Jagadish J\*\*



GitHub: https://github.com/Sachin19-jaga



Project: \[KisanSaathi](https://github.com/Sachin19-jaga/KisanSaathi)



\---



\## 📜 License



No license has been selected yet. All rights are reserved by default unless a license is added to this repository.



