"""Helpers for writing re-runnable sections of Markdown reports."""
import os


def write_section(path, name, markdown):
    """Replace the text between <!-- BEGIN name --> and <!-- END name --> in path.

    If the markers are missing, the section is appended. Everything outside the markers is kept.
    """
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    block = f"{begin}\n{markdown.strip()}\n{end}"
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if begin in text and end in text:
        a = text.index(begin)
        b = text.index(end, a) + len(end)
        text = text[:a] + block + text[b:]
    else:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
