# Demo: RAG, MCP, and Hybrid Search

## What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation (RAG) is a technique that enhances Large Language Models
(LLMs) by retrieving relevant documents from a knowledge base before generating answers.
This grounds the model's output in factual data, reducing hallucinations.

## How does MCP fit into RAG systems?

The Model Context Protocol (MCP) is a standard protocol for connecting AI models to
external tools and data sources. In a RAG system, MCP enables:

- Standardized tool definitions for querying knowledge bases
- Clean separation between the AI client and the retrieval server
- Cross-platform compatibility (VS Code, Claude Desktop, Cursor)

## What is Hybrid Search?

Hybrid Search combines two complementary retrieval strategies:

### BM25 (Sparse Retrieval)
BM25 is a keyword-based retrieval algorithm that excels at exact term matching.
It uses TF-IDF-like scoring with document length normalization.
BM25 is especially good for:
- Proper nouns and technical terms
- Exact phrase matching
- Chinese text with jieba tokenization

### Dense Retrieval (Semantic Search)
Dense retrieval uses embedding models to convert text into dense vectors.
Similarity is measured by cosine distance in the embedding space.
It excels at:
- Synonym matching
- Semantic understanding
- Cross-lingual retrieval

### RRF Fusion (Reciprocal Rank Fusion)
RRF combines BM25 and Dense results without requiring score calibration:
`Score = 1 / (k + rank)` where k=60 is the standard smoothing constant.

## What is Reranking?

Reranking is a two-stage retrieval architecture:
1. **Coarse retrieval**: Fast, high-recall search (BM25 + Dense → RRF)
2. **Fine reranking**: Slow, high-precision scoring of top candidates

Common reranking approaches:
- **Cross-Encoder**: Specialized model like ms-marco-MiniLM-L-6-v2
- **LLM Rerank**: Use an LLM to score relevance of each candidate

## Key Evaluation Metrics for RAG

- **HitRate@k**: Fraction of queries where top-k contains a relevant chunk
- **MRR (Mean Reciprocal Rank)**: Average of 1/rank of the first relevant chunk
- **NDCG@k**: Normalized Discounted Cumulative Gain, considers ranking position
- **Faithfulness**: Whether the answer is grounded in the retrieved context
- **Answer Relevancy**: Whether the answer addresses the query

## Configuration Tips

1. Set `chunk_size` between 500-1500 tokens depending on content density
2. Use `chunk_overlap` of 10-20% to preserve context across chunk boundaries
3. Enable `rerank.enabled: true` for higher precision at the cost of latency
4. For Chinese documents, ensure `jieba` is installed for BM25 tokenization
