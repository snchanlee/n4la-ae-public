"""Freeze locally exported Wiki/C4 JSONL inputs; never fetch datasets."""

import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--wiki-jsonl", type=Path, required=True)
p.add_argument("--c4-jsonl", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--wiki-revision", required=True)
p.add_argument("--c4-revision", required=True)
a = p.parse_args()


def texts(path, limit=None):
    out = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            if not isinstance(text, str):
                raise ValueError("Every text must be a string")
            if text.strip():
                out.append(text)
            if limit and len(out) == limit:
                break
    return out


wiki = texts(a.wiki_jsonl)
c4 = texts(a.c4_jsonl, 2048)
if not wiki or len(c4) != 2048:
    raise ValueError(
        "Need nonempty complete Wiki test and at least 2048 nonempty C4 validation rows"
    )
a.output.mkdir(parents=True, exist_ok=False)
receipts = []
for name, rows, revision in [
    ("wikitext2_raw_test.json", wiki, a.wiki_revision),
    ("c4_validation_first_2048.json", c4, a.c4_revision),
]:
    path = a.output / name
    path.write_text(json.dumps(dict(texts=rows), ensure_ascii=False) + "\n")
    receipts.append(
        dict(
            file=name,
            texts=len(rows),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            dataset_revision=revision,
        )
    )
(a.output / "input_receipts.json").write_text(
    json.dumps(
        dict(
            scope="New local freeze; compare hashes/tokenization to reference before claiming identity",
            files=receipts,
        ),
        indent=2,
    )
    + "\n"
)
print(json.dumps(receipts, indent=2))
