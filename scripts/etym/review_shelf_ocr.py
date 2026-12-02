"""Apply two source-checked character corrections only to the matching OCR text."""

import hashlib
import json
import sqlite3
from scripts.etym.prepare_reference_shelf import PRIVATE, PUBLIC
from scripts.etym.read_scanned_pages import KEYS

CHANGES = {
    "db79f8f6fb81712924467897f1f0dfb74e400155d3abf38bf10ec200ac1e4af2": ("个", "佃"),
    "559eddc533fcd4e6cf4db4d7bc92f9cfeae24efeddcd90d3c5953d3f6d13bced": ("@", "②"),
}


def main():
    found = set()
    items = []
    for key in KEYS:
        with sqlite3.connect(PRIVATE / (key + ".sqlite3")) as db:
            rows = db.execute(
                "select rowid,page,box,text from ocr_line order by page,rowid"
            ).fetchall()
            db.execute("DROP TABLE IF EXISTS ocr_review")
            db.execute("CREATE TABLE ocr_review(id INTEGER PRIMARY KEY,reviewed TEXT)")
            for j in range(3):
                idx, page, box, text = rows[len(rows) * (2 * j + 1) // 6]
                h = hashlib.sha256(text.encode()).hexdigest()
                change = CHANGES.get(h)
                if change:
                    old, new = change
                    assert text.count(old) == 1
                    text = text.replace(old, new)
                    found.add(h)
                db.execute("INSERT INTO ocr_review VALUES(?,?)", (idx, text))
                items.append(
                    dict(
                        book=key,
                        page=page,
                        box=json.loads(box),
                        source_text_sha256=h,
                        character_corrected=bool(change),
                    )
                )
            db.execute("DROP VIEW IF EXISTS ocr_reading")
            db.execute(
                "CREATE VIEW ocr_reading AS SELECT l.page,l.box,l.confidence,COALESCE(r.reviewed,l.text) AS text,(r.id IS NOT NULL) AS spot_checked FROM ocr_line l LEFT JOIN ocr_review r ON r.id=l.rowid"
            )
    if found != set(CHANGES):
        raise ValueError("Unexpected OCR version; inspect source pixels")
    PUBLIC.with_name("reference_shelf_spot_checks.json").write_text(
        json.dumps(items, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
