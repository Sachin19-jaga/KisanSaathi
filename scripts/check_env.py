"""Quick Phase 0 check: run `python scripts/check_env.py` (or inside the api container)."""
import json
import sys

sys.path.insert(0, ".")
from api.main import check_chroma, check_neo4j, check_ollama  # noqa: E402

results = {"neo4j": check_neo4j(), "chroma": check_chroma(), "ollama": check_ollama()}
print(json.dumps(results, indent=2))
sys.exit(0 if results["neo4j"]["ok"] and results["chroma"]["ok"] else 1)
