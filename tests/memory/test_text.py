import asyncio

import pytest
from hypothesis import given, strategies as st

from app.contracts import Transcript
from app.memory import text
from app.ports.fakes import FakeEmbedder


@pytest.mark.parametrize("a,b", [("nahi", "nahin"), ("nahi", "nhi"), ("nahi", "नहीं"), ("fees", "फीस"), ("fees", "fee"),
                                 ("mehnga", "महंगा"), ("loan", "लोन"), ("lakh", "लाख"), ("puchna", "पूछना")])
def test_spelling_variants_and_scripts_collapse(a, b):
    assert text.canon(a) == text.canon(b)


@given(st.text(max_size=100))
def test_canon_idempotent(s):
    assert text.canon(text.canon(s)) == text.canon(s)


def test_episode_text_uses_prospect_words_only_plus_category_tags():
    t = Transcript.from_text("c", "[0] counsellor: Our flagship programme has amazing placements\n[1] student: फीस बहुत ज्यादा है\n")
    e = text.episode_text(t, ["fees"])
    assert "placement" not in e and "amazing" not in e and "fees" in e and "objection_fees" in e and "zyada" in e


def test_episode_text_and_summary_bounded():
    t = Transcript.from_text("c", "\n".join(f"[{i}] student: " + "word " * 600 for i in range(4)))
    assert len(text.episode_text(t)) <= 1500 and len(text.episode_summary(t)) <= 240


def test_devanagari_query_retrieves_roman_script_episode_with_fake_embedder():
    emb = FakeEmbedder()
    async def go():
        docs = {"roman": "fees bahut mehnga hai loan chahiye", "other": "placement guarantee hai kya college"}
        vecs = {k: (await emb.embed([text.canon(v)], timeout_s=1))[0] for k, v in docs.items()}
        q = (await emb.embed([text.canon("फीस बहुत महंगा है लोन चाहिए")], timeout_s=1))[0]
        return {k: sum(a * b for a, b in zip(q, v)) for k, v in vecs.items()}
    s = asyncio.run(go())
    assert s["roman"] > 0.8 > s["other"]
