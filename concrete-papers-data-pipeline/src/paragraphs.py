"""Greedy, order-preserving chunk assembly with indivisible tables and paragraphs."""


def pack_paragraphs(section, tokenizer, limit):
    if limit <= 0:
        raise ValueError("Expected a positive token limit")
    chunks = []
    pending = ""
    for paragraph in section.split("\n\n"):
        if not paragraph.strip():
            continue
        candidate = pending + "\n\n" + paragraph if pending else paragraph
        if pending and len(tokenizer.encode(candidate)) > limit:
            chunks.append(pending)
            pending = paragraph
        else:
            pending = candidate
    if pending:
        chunks.append(pending)
    return chunks
