from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
POLICIES_PATH = ROOT / "policies.json"
TOOLS_SCHEMA_PATH = ROOT / "tools_schema.json"
