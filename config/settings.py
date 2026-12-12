DOCS_PATH = "docs"
CHROMA_PATH = "chroma_data"
COLLECTION_NAME = "rag_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Chunking
CHAR_CHUNK_SIZE = 500
CHAR_CHUNK_OVERLAP = 50
SEMANTIC_MAX_WORDS = 400      # sections above this trigger H3 splitting

# Retrieval
TOP_K = 5

# Generation
LLM_PROVIDER = "gemini"       # "gemini" or "openai"
GEMINI_MODEL = "gemini-3.5-flash"
OPENAI_MODEL = "gpt-4o-mini"
LLM_MAX_TOKENS = 1024
