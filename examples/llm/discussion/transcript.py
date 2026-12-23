"""Print room posts from AWERE's records JSONL."""

import json
import sys


def posts(records):
    for row in records:
        if row["record_type"] == "run.committed":
            for output in row["payload"]["result"]["outputs"]:
                if output["port"] == "posted":
                    yield output["value"]


if __name__ == "__main__":
    for post in posts(map(json.loads, sys.stdin)):
        text = " ".join(part["text"] for part in post["content"] if part["type"] == "text")
        print(f'{post["id"]} {post["sender"]} {text}')
