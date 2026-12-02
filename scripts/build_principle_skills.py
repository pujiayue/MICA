"""Convert document-style CodingSkill libraries into principle-level skills."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mica.skills.principle_skill import PrincipleLibrary, principle_from_coding_skill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input CodingSkill library JSON")
    ap.add_argument("--output", required=True, help="Output principle library JSON")
    args = ap.parse_args()

    src = Path(args.input)
    data = json.loads(src.read_text())
    raw_skills = data.get("skills", data if isinstance(data, list) else [])
    principles = [principle_from_coding_skill(skill) for skill in raw_skills]
    lib = PrincipleLibrary(
        version="0.1",
        source=str(src),
        skills=principles,
    )
    lib.save(args.output)

    print(f"input_skills={len(raw_skills)}")
    print(f"principle_skills={len(principles)}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
