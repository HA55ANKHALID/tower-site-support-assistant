# Tower Site Support Assistant — architecture

```mermaid
flowchart TD
    U[Streamlit: question, site ID, optional panel ID] --> A[LangChain Gemini agent: bounded recursion]
    A --> K[Knowledge search]
    A --> I[Image analysis]
    A --> R[Artifact retrieval]
    A --> S[Site and incident lookup]
    K --> V[Gemini embeddings / FAISS semantic]
    K --> B[BM25 exact keyword ranking]
    V --> F[Reciprocal rank fusion]
    B --> F
    F --> RR[Gemini relevance reranker]
    RR --> A
    R --> C[Allow-listed JSON catalogue and original PNGs]
    C --> I
    I --> G[Gemini vision on original PNG]
    G --> A
    S --> D[Read-only CSV fixtures]
    D --> A
    A --> O[Answer with evidence citations]
    A --> T[Separate tool trace]
```

Runtime uses only original knowledge, site register, incident history and catalogue images. Evaluation cases and expected answers are excluded from retrieval. The agent cannot write to field systems. The evaluation runner reads test rubrics separately after answers have been produced.
