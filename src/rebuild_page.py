"""Put an already-built page's data into the current site/template.html, so a design
change can go live (task=deploy) without a full refresh. Standard library only.

Run:  python src/rebuild_page.py <built page> <output page>
"""
import re
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "site" / "template.html"
SLOTS = {
    "__SITE_DATA_JSON__": r'<script id="site-data" type="application/json">(.*?)</script>',
    "__FERMIN_IMG__": r'<img id="ferminImg" src="([^"]*)"',
}


def rebuild(page: str, template: str) -> str:
    for slot, pattern in SLOTS.items():
        found = re.search(pattern, page, re.S)
        if not found or slot not in template:
            raise SystemExit(f"can't rebuild the page: no {slot} in the built page or the template")
        template = template.replace(slot, found.group(1))
    return template


if __name__ == "__main__":
    built, out = map(Path, sys.argv[1:3])
    out.write_text(rebuild(built.read_text(encoding="utf-8"), TEMPLATE.read_text(encoding="utf-8")), encoding="utf-8")
