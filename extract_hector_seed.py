"""Build Hector's safe Neon seed from the first-person section of the ledger.

The extractor deliberately stops before "Knowledge withheld from Hector" so
private Scarlet narration can never enter his retrieval corpus by accident.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SECTION_START = "## Provisional first-person seed memories"
SECTION_END = "## Knowledge withheld from Hector"
MEMORY_RE = re.compile(
    r"^### Memory\s+([^—\n]+?)\s+—\s+(.+?)\n(.*?)(?=^### Memory\s+|\Z)",
    re.M | re.S,
)


def extract(source: Path) -> list[dict[str, str]]:
    text = source.read_text(encoding="utf-8")
    if SECTION_START not in text or SECTION_END not in text:
        raise ValueError("Ledger is missing the safe seed boundaries")
    safe = text.split(SECTION_START, 1)[1].split(SECTION_END, 1)[0]
    records: list[dict[str, str]] = []
    for match in MEMORY_RE.finditer(safe):
        memory_key = match.group(1).strip()
        title = match.group(2).strip()
        body = match.group(3).strip()
        anchors = ""
        if "**Retrieval anchors:**" in body:
            body, anchors = body.split("**Retrieval anchors:**", 1)
            body = body.strip()
            anchors = anchors.strip()
        memory = f"{title}\n\n{body}"
        if anchors:
            memory += f"\n\nRetrieval anchors: {anchors}"
        records.append(
            {
                "seed_key": memory_key,
                "title": title,
                "memory": memory,
            }
        )
    if len(records) != 29:
        raise ValueError(f"Expected 29 safe memories, extracted {len(records)}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = extract(args.ledger)
    args.output.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} Hector-safe seed memories to {args.output}")


if __name__ == "__main__":
    main()
