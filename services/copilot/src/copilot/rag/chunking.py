def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap smaller than size")
    return [text[start : start + size] for start in range(0, len(text), size - overlap)] or [""]
