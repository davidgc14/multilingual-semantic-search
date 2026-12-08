from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_ROOT = PROJECT_ROOT / "cache"

# Subdirectories for the model cache
HF_CACHE_DIR = CACHE_ROOT / "huggingface"
EMBEDDINGS_CACHE_DIR = CACHE_ROOT / "embeddings"

# Create cache directories on import
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = {
    "english": "English",
    "spanish": "Spanish",
    "german": "German",
    "chinese": "Chinese",
}

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

STAGE1_K = 50
STAGE2_K = 10
STAGE3_K = 5

FUSION_PRIMARY_WEIGHT = 0.6
FUSION_SECONDARY_WEIGHT = 0.4