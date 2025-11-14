# Self-Improving Retrieval + Reasoning Agent Using DSPy

A production-ready, self-optimizing Retrieval-Augmented Generation (RAG) system that automatically improves its performance through prompt optimization and parameter tuning using DSPy.

## Features

- **Multi-backend Retrieval**: Vector databases (ChromaDB), Elasticsearch, and ColBERT
- **Self-Improvement Loop**: Continuous optimization using DSPy's BootstrapFewShot and MIPRO
- **Performance Monitoring**: Comprehensive metrics for accuracy, latency, and cost
- **FastAPI Deployment**: Production-ready API with authentication and rate limiting
- **Knowledge Base Management**: Document ingestion pipeline with multiple formats
- **Evaluation Framework**: Benchmark datasets and continuous evaluation

## Quick Start

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- OpenAI API key (or other LLM provider)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Darwee4/Self-Improving-Retrieval-Reasoning-Agent-Using-DSPy.git
cd Self-Improving-Retrieval-Reasoning-Agent-Using-DSPy
```

2. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

3. Start the services:
```bash
docker-compose up -d
```

4. Install Python dependencies:
```bash
pip install -r requirements.txt
```

5. Ingest sample documents:
```bash
python scripts/ingest_documents.py --path data/documents/sample/
```

6. Run the optimization cycle:
```bash
python scripts/run_optimization.py
```

7. Start the API server:
```bash
python -m app.main
```

### Usage

#### Query the RAG System

```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/query",
    json={
        "question": "What are the main features of this system?",
        "top_k": 5
    },
    headers={"Authorization": "Bearer your-api-key"}
)

print(response.json())
```

#### API Endpoints

- `POST /api/v1/query` - Query the RAG system
- `POST /api/v1/optimize` - Run optimization cycle
- `GET /api/v1/metrics/performance` - Get performance metrics
- `POST /api/v1/feedback` - Provide feedback for improvement

## Architecture

### Core Components

1. **Retrieval Module**: Multi-backend document retrieval with configurable strategies
2. **Reasoning Chain**: Multi-hop reasoning using DSPy's ChainOfThought
3. **Answer Generation**: Context-aware answer synthesis with citations
4. **Optimization Framework**: Automatic prompt and parameter tuning
5. **Performance Monitoring**: Comprehensive metrics and cost tracking

### Self-Improvement Loop

1. **Data Collection**: Log queries and collect user feedback
2. **Dataset Augmentation**: Convert feedback to training examples
3. **Periodic Retraining**: Run DSPy optimization cycles
4. **Model Deployment**: Automatic deployment if metrics improve

## Configuration

Key environment variables:

```bash
# LLM Configuration
LLM_MODEL=gpt-4-turbo-preview
LLM_API_KEY=your_api_key

# Vector Store
VECTOR_DB=chromadb
EMBEDDING_MODEL=text-embedding-3-small

# Optimization
OPTIMIZATION_METRIC=answer_accuracy
OPTIMIZATION_SCHEDULER=0 2 * * *  # 2 AM daily
```

## Performance Targets

- **Accuracy**: >80% on evaluation dataset
- **Latency**: <2s p95 end-to-end
- **Cost**: <$0.05 per query
- **Retrieval Precision**: >0.7 for top-5 docs

## Documentation

- [API Documentation](docs/api.md)
- [DSPy Pipeline Guide](docs/dspy_pipeline.md)
- [Deployment Guide](docs/deployment.md)
- [Optimization Guide](docs/optimization.md)

## License

MIT License
