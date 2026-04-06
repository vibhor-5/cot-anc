from __future__ import annotations

import pytest

pytest.importorskip("torch")

from app.analysis.sentence_split import split_sentences
from app.analysis.token_boundaries import tokenize_with_sentence_ranges


def test_token_boundaries_cover_full_sequence(mock_tokenizer) -> None:
    text = "Alpha beta. Gamma delta."
    spans = split_sentences(text)
    mapping = tokenize_with_sentence_ranges(text, spans, mock_tokenizer)

    assert mapping.token_ranges == [(0, 2), (2, 4)]
    assert mapping.input_ids.shape == (1, 4)
