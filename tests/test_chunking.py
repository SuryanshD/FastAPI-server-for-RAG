import pytest

from app.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("  hello   world \n", chunk_size=100, overlap=10) == ["hello world"]


def test_empty_or_whitespace_gives_no_chunks():
    assert chunk_text("", 100, 10) == []
    assert chunk_text(" \n\t ", 100, 10) == []


def test_chunks_respect_size_and_word_boundaries():
    words = [f"word{i}" for i in range(400)]
    chunks = chunk_text(" ".join(words), chunk_size=120, overlap=30)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 120
        # no word was cut in half
        assert all(w in words for w in chunk.split())


def test_every_word_survives_and_chunks_overlap():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_text(" ".join(words), chunk_size=100, overlap=25)
    seen = {w for c in chunks for w in c.split()}
    assert seen == set(words)
    # consecutive chunks share at least one word
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert set(a.split()) & set(b.split())


def test_one_very_long_word_still_terminates():
    chunks = chunk_text("x" * 1000, chunk_size=100, overlap=20)
    assert "".join(chunks).count("x") >= 1000
    assert all(len(c) <= 100 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size, overlap)
