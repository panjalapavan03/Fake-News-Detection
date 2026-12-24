import requests

import verifier as v
from text_processing import clean_text

EV = [v.Evidence("news", "Title", "Source", "https://example.com")]


def test_input_check():
    assert v.check_input("Is it true that India won the 2024 T20 World Cup?")[0]
    assert v.check_input("Drinking bleach cures COVID-19.")[0]
    assert not v.check_input("hello")[0]
    assert not v.check_input("write a poem about news")[0]
    assert not v.check_input("What is the capital of India?")[0]


def test_valid_verdict():
    r = v.parse_verdict('{"verdict":"false","explanation":"x","cited":[1]}', EV)
    assert (r.verdict, r.cited) == ("FALSE", [1])


def test_verdict_without_valid_citation_is_rejected():
    for cited in ("[]", "[7]", "[true]"):
        assert v.parse_verdict('{"verdict":"TRUE","cited":%s}' % cited, EV).verdict == "UNVERIFIED"


def test_bad_ai_output():
    for text in ("", "yes it is true", '{"verdict":"MAYBE"}', "{broken}"):
        assert v.parse_verdict(text, EV).verdict == "UNVERIFIED"


def test_news_parsing():
    xml = b"<rss><channel><item><title>T</title><link>https://a.b</link><source>S</source></item></channel></rss>"
    assert v.parse_news(xml)[0].source == "S"


def test_network_failure_gives_no_verdict(monkeypatch):
    def fail(*a, **k):
        raise requests.ConnectionError("secret")
    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setattr(requests, "post", fail)
    r = v.verify("Drinking bleach cures COVID-19.", "key", "fact")
    assert r.verdict == "UNVERIFIED" and len(r.warnings) == 3
    assert "secret" not in str(r.warnings)


def test_full_flow(monkeypatch):
    monkeypatch.setattr(v, "gather_evidence", lambda *a: (EV, []))
    monkeypatch.setattr(v, "ask_gemini", lambda *a: '{"verdict":"TRUE","explanation":"ok","cited":[1]}')
    assert v.verify("Some factual claim here.", "key").verdict == "TRUE"


def test_likely_verdict_needs_no_citation():
    assert v.parse_verdict('{"verdict":"likely false","cited":[]}', EV).verdict == "LIKELY FALSE"


def test_ai_failure_shows_reason_and_tries_backup(monkeypatch):
    used = []
    def fail(prompt, key, model):
        used.append(model)
        raise requests.ConnectionError()
    monkeypatch.setattr(v, "gather_evidence", lambda *a: (EV, []))
    monkeypatch.setattr(v, "ask_gemini", fail)
    r = v.verify("Some factual claim here.", "key")
    assert "ConnectionError" in r.explanation and used == [v.DEFAULT_MODEL, v.BACKUP_MODEL]


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setattr(v, "gather_evidence", lambda *a: ([], []))
    assert "no GROQ_API_KEY" in v.verify("Some factual claim here.").explanation


def test_reuters_dateline_removed():
    assert "reuters" not in clean_text("WASHINGTON (Reuters) - The senate voted today.")


def test_groq_is_used_when_key_is_set(monkeypatch):
    monkeypatch.setattr(v, "gather_evidence", lambda *a: (EV, []))
    monkeypatch.setattr(v, "ask_groq", lambda *a: '{"verdict":"FALSE","cited":[1]}')
    assert v.verify("Some factual claim here.", groq_key="k").verdict == "FALSE"
