import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
import json

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent.parent / ".env")
except ImportError:
    pass

@dataclass
class Config:
    WORKSPACE_ROOT: Path = Path(__file__).parent.parent.parent.resolve()
    
    # Provider Mode: "simple" (single OpenAI-compatible API) or "dual" (DeepSeek + Qwen VL)
    LLM_PROVIDER: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "simple"))
    
    # --- Simple Single Provider Configuration ---
    SIMPLE_API_KEY: str = field(default_factory=lambda: os.getenv("SIMPLE_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    SIMPLE_BASE_URL: str = field(default_factory=lambda: os.getenv("SIMPLE_BASE_URL", "https://api.openai.com/v1"))
    SIMPLE_MODEL: str = field(default_factory=lambda: os.getenv("SIMPLE_MODEL", "gpt-4o"))
    EXTRACTION_MODEL: str = field(default_factory=lambda: os.getenv("EXTRACTION_MODEL", "gemini-3.8-flash"))
    WRITING_MODEL: str = field(default_factory=lambda: os.getenv("WRITING_MODEL", "gemini-4-neon"))
    
    # --- Dual Provider Configuration ---
    MAIN_PROVIDER: str = field(default_factory=lambda: os.getenv("MAIN_PROVIDER", "opencode"))
    MAIN_MODEL: str = field(default_factory=lambda: os.getenv("MAIN_MODEL", "deepseek-v4-flash-free"))
    MAIN_BASE_URL: str = field(default_factory=lambda: os.getenv("MAIN_BASE_URL", "http://localhost:3284/v1"))
    
    VISION_PROVIDER: str = field(default_factory=lambda: os.getenv("VISION_PROVIDER", "ollama"))
    VISION_MODEL: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "qwen2.5vl:3b"))
    VISION_BASE_URL: str = field(default_factory=lambda: os.getenv("VISION_BASE_URL", "http://localhost:11434"))
    VISION_ROUTING_ENABLED: bool = field(default_factory=lambda: os.getenv("VISION_ROUTING_ENABLED", "true").lower() == "true")
    
    # Token & Context Limits
    MAX_CONTEXT_TOKENS: int = 100000
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_CONCURRENCY: int = field(
        default_factory=lambda: max(1, int(os.getenv("LLM_MAX_CONCURRENCY", "5")))
    )

    # --- OCR & Page Mapping Configuration ---
    OCR_ENABLED: bool = field(default_factory=lambda: os.getenv("OCR_ENABLED", "true").lower() == "true")
    OCR_ENGINE: str = field(default_factory=lambda: os.getenv("OCR_ENGINE", "tesseract"))
    TESSERACT_CMD: str = field(default_factory=lambda: os.getenv("TESSERACT_CMD", "tesseract"))
    OCR_LANG: str = field(default_factory=lambda: os.getenv("OCR_LANG", "eng"))
    OCR_DPI: int = field(default_factory=lambda: int(os.getenv("OCR_DPI", "300")))
    OCR_MIN_CHARS: int = field(default_factory=lambda: int(os.getenv("OCR_MIN_CHARS", "30")))
    OCR_FORCE_PAGE: bool = field(default_factory=lambda: os.getenv("OCR_FORCE_PAGE", "false").lower() == "true")

    # --- Figure Extraction Configuration ---
    FIGURE_OCR_ENABLED: bool = field(default_factory=lambda: os.getenv("FIGURE_OCR_ENABLED", "true").lower() == "true")
    FIGURE_EXTRACTION_ENABLED: bool = field(default_factory=lambda: os.getenv("FIGURE_EXTRACTION_ENABLED", "true").lower() == "true")

    # --- Extraction Pass Budget ---
    PASS_INPUT_TOKEN_BUDGET: int = field(default_factory=lambda: int(os.getenv("PASS_INPUT_TOKEN_BUDGET", "45000")))
    PASS_OVERLAP_UNITS: int = field(default_factory=lambda: int(os.getenv("PASS_OVERLAP_UNITS", "2")))

    # --- Grounding Verification Thresholds ---
    GROUNDING_FUZZY_THRESHOLD: float = field(default_factory=lambda: float(os.getenv("GROUNDING_FUZZY_THRESHOLD", "95.0")))
    GROUNDING_FUZZY_THRESHOLD_OCR: float = field(default_factory=lambda: float(os.getenv("GROUNDING_FUZZY_THRESHOLD_OCR", "92.0")))
    TABLE_VERIFICATION: bool = field(default_factory=lambda: os.getenv("TABLE_VERIFICATION", "true").lower() == "true")
    STRICT_PAGE_GROUNDING: bool = field(default_factory=lambda: os.getenv("STRICT_PAGE_GROUNDING", "true").lower() == "true")
    
    # Academic Database Integrations
    NCBI_API_KEY: str = field(default_factory=lambda: os.getenv("NCBI_API_KEY", ""))
    OPENALEX_API_KEY: str = field(default_factory=lambda: os.getenv("OPENALEX_API_KEY", ""))
    SCIENCEDIRECT_API_KEY: str = field(default_factory=lambda: os.getenv("SCIENCEDIRECT_API_KEY", ""))
    APIFY_TOKEN: str = field(default_factory=lambda: os.getenv("APIFY_TOKEN", ""))
    FINDPAPERS_EMAIL: str = field(default_factory=lambda: os.getenv("FINDPAPERS_EMAIL", ""))

    # --- Image Search Integrations (provider-chained fallback) ---
    # SerpApi Google Images -> Google Custom Search JSON API -> Brave Images.
    # Free tiers: SerpApi 100/month, Google CSE 100/day, Brave 2,000/month.
    SERP_API_KEY: str = field(default_factory=lambda: os.getenv("SERP_API_KEY", os.getenv("SERPAPI_API_KEY", "")))
    GOOGLE_CSE_API_KEY: str = field(default_factory=lambda: os.getenv(
        "GOOGLE_CSE_API_KEY",
        os.getenv("GOOGLE_API_KEY", ""),
    ))
    GOOGLE_CSE_ID: str = field(default_factory=lambda: os.getenv(
        "GOOGLE_CSE_ID",
        os.getenv("GOOGLE_SEARCH_ENGINE_ID", os.getenv("GOOGLE_CX", os.getenv("Search engine ID", ""))),
    ))
    BRAVE_API_KEY: str = field(default_factory=lambda: os.getenv(
        "BRAVE_API_KEY",
        os.getenv("BRAVE_SEARCH_API_KEY", ""),
    ))
    IMAGE_SEARCH_PROVIDER_ORDER: str = field(default_factory=lambda: os.getenv(
        "IMAGE_SEARCH_PROVIDER_ORDER", "serpapi,brave,browser"
    ))
    IMAGE_SEARCH_TIMEOUT: int = field(default_factory=lambda: int(os.getenv("IMAGE_SEARCH_TIMEOUT", "20")))
    IMAGE_SEARCH_BROWSER_TIMEOUT: int = field(default_factory=lambda: int(
        os.getenv("IMAGE_SEARCH_BROWSER_TIMEOUT", "150")
    ))
    IMAGE_SEARCH_QUOTA_ENABLED: bool = field(default_factory=lambda: os.getenv(
        "IMAGE_SEARCH_QUOTA_ENABLED", "true"
    ).lower() == "true")
    IMAGE_SEARCH_QUOTA_FILE: Path = field(default_factory=lambda: Path(
        os.getenv("IMAGE_SEARCH_QUOTA_FILE", "")
    ) if os.getenv("IMAGE_SEARCH_QUOTA_FILE") else (
        Path(__file__).parent.parent.parent.resolve() / ".cache" / "image_search_quota.json"
    ))
    
    # Browser Engine Automation
    BROWSER_HEADLESS: bool = field(default_factory=lambda: os.getenv("BROWSER_HEADLESS", "false").lower() == "true")
    BROWSER_PROXY_SERVER: str = field(default_factory=lambda: os.getenv("PROXY_SERVER", ""))
    BROWSER_PROXY_USERNAME: str = field(default_factory=lambda: os.getenv("PROXY_USERNAME", ""))
    BROWSER_PROXY_PASSWORD: str = field(default_factory=lambda: os.getenv("PROXY_PASSWORD", ""))
    
    # Output Settings
    OUTPUT_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.resolve() / "outputs")
    DEFAULT_OUTPUT_FORMAT: str = "both"  # md, docx, or both
    
    # Prompts & Skills Directory
    PROMPTS_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent.resolve() / "prompts")
    TEMPLATES_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent.resolve() / "templates")

def load_config() -> Config:
    config_file = Path(__file__).parent.parent.parent / "config.json"
    default_config = Config()
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            for key, val in data.items():
                if hasattr(default_config, key):
                    if key in (
                        "WORKSPACE_ROOT",
                        "OUTPUT_DIR",
                        "PROMPTS_DIR",
                        "TEMPLATES_DIR",
                        "IMAGE_SEARCH_QUOTA_FILE",
                    ):
                        p = Path(val)
                        # Resolve relative paths against workspace root, not CWD
                        if not p.is_absolute():
                            p = default_config.WORKSPACE_ROOT / p
                        setattr(default_config, key, p)
                    elif isinstance(getattr(default_config, key), bool):
                        # config.json may carry booleans as "false"/"no" strings;
                        # bool("false") would incorrectly evaluate to True.
                        if isinstance(val, str):
                            setattr(default_config, key, val.strip().lower() in ("1", "true", "yes", "on"))
                        else:
                            setattr(default_config, key, bool(val))

                    else:
                        setattr(default_config, key, val)
        except Exception as e:
            logger.warning("Error reading config.json: %s. Using default config.", e)
    return default_config

_config_instance = None

def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    return _config_instance
