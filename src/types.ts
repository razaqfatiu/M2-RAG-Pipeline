export interface ChunkMetadata {
  id: string;
  text: string;
  source: string;
  startLine: number;
  endLine: number;
  tokenCount: number;
}

export interface ChunkRecord extends ChunkMetadata {
  embedding: number[];
}

export interface KnowledgeBaseFile {
  metadata: {
    createdAt: string;
    documentSource: string;
    chunkStrategy: string;
    totalChunks: number;
    embeddingModel: string;
  };
  chunks: ChunkRecord[];
}

export interface AnnRetrievalMatch {
  id: string;
  score: number;
  metadata?: {
    text?: string;
    startLine?: number;
    endLine?: number;
    source?: string;
  };
  provider?: 'pinecone' | 'faiss';
}

export interface RetrievalResult {
  chunk_id: string;
  text: string;
  score: number;
  vector_score: number;
  knn_vector_score: number;
  ann_vector_score: number;
  lexical_score: number;
  startLine: number;
  endLine: number;
  source?: string;
}

export interface RagResponse {
  user_question: string;
  system_answer: string;
  chunks_related: RetrievalResult[];
  quality_score?: number | null;
}
