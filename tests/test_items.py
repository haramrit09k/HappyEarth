"""Checks that items.json covers every class the model can predict. Run: python tests/test_items.py"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "clf.py").read_text()
classes = json.loads(re.search(r"classes = (\[.*?\])", src).group(1).replace("'", '"'))
data = json.loads((ROOT / "items.json").read_text())


def test_items():
    items, sources = data["items"], data["_sources"]
    assert set(items) == set(classes), set(items) ^ set(classes)
    for key, item in items.items():
        assert item["action"] in {"Recycle", "Compost", "Reuse", "Wet waste", "Special"}, key
        assert item["bin"] in {"wet", "dry"}, key
        assert item["steps"] and item["reuse"] and item["footprint"]["text"], key
        assert item["footprint"]["source"] in (None, *sources), key


if __name__ == "__main__":
    test_items()
    print("items.json OK:", len(classes), "classes")
