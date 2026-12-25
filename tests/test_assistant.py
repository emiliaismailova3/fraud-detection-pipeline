"""The assistant shows an LLM answer only when it passes the checks."""
import pytest

from src.api.main import ExplainRequest, explainer, to_explainable
from src.assistant import EXAMPLE, PER_MINUTE, T, Assistant, facts, problems

BAD_TX = dict(amt=412, uid_prev_mean_amt=41, uid_prev_max_amt=61, uid_tx_last_1h=5, uid_tx_last_24h=5, uid_prev_tx=10, card_risk=0.2, address_missing=1, ip_hidden=1, c1=20, c2=20, c6=15, c11=15, c13=0, c14=0)
GOOD = {"why": "Karta, çox güman, 20-yə yaxın fərqli ünvan və əlaqə bağlıdır. Oxşar kartlarda fraud 20%-dir.",
        "call": ["Kartınızla indi 412 USD ödəniş edilir.", "Bu ödənişi siz edirsiniz?"]}


def case(**change):
    row = to_explainable(ExplainRequest(**{**BAD_TX, **change}))
    return row, explainer.explain(row)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")


def test_good_answer_is_shown_and_cached(key):
    calls = []
    a = Assistant(lambda f, lang, k, fb: calls.append(1) or dict(GOOD))
    assert a.advise(*case(), "az")["source"] == "ai" and a.advise(*case(), "az")["why"] == GOOD["why"]
    assert len(calls) == 1


ASK = "Bu ödənişi siz edirsiniz?"


@pytest.mark.parametrize("change", [
    {"why": "Karta, çox güman, 57 fərqli ünvan bağlıdır."},                       # invented number
    {"why": "Karta 20 fərqli ünvan və əlaqə bağlıdır."},                          # a guess told as a fact
    {"why": "Çox güman, məbləğ adi ödənişdən çox böyükdür."},                     # invented comparison
    {"why": "С картой, скорее всего, связано около 20 разных адресов и контактов."},   # wrong language
    {"call": ["Kartınızla 412 USD ödəniş edilir, SMS kodunu deyin.", ASK]},       # asks for a secret
    {"call": ["Riskiniz 98-dir, 412 USD ödəniş edilir.", ASK]},                   # tells the client the score
    {"call": ["Salam, mən fraud analitiki Zauram. 412 USD ödəniş var.", ASK]},    # invented person
    {"call": ["Mən [ad]. Kartınızla 412 USD ödəniş edilir.", ASK]},               # placeholder
    {"call": []}, {"call": [ASK]}, {"why": None},
])
def test_bad_answer_is_replaced_by_the_template(key, change):
    out = Assistant(lambda f, lang, k, fb: {**GOOD, **change}).advise(*case(), "az")
    assert out["source"] == "template" and "412" in " ".join(out["call"])


def test_second_try_gets_the_reasons_for_the_rejection(key):
    seen = []
    a = Assistant(lambda f, lang, k, fb: seen.append(fb) or ({**GOOD, "call": []} if fb is None else dict(GOOD)))
    out = a.advise(*case(), "az")
    assert out["source"] == "ai" and seen[1][1] and out["call"][0].startswith("Salam")


def test_failure_limit_and_missing_key(key, monkeypatch):
    def broken(*_):
        raise TimeoutError
    assert Assistant(broken).advise(*case(), "ru")["source"] == "template"
    a = Assistant(lambda f, lang, k, fb: dict(GOOD))
    assert [a.advise(*case(uid_prev_mean_amt=41 - i), "az")["source"] for i in range(PER_MINUTE + 1)][-1] == "template"
    monkeypatch.delenv("GROQ_API_KEY")
    assert Assistant(lambda *_: 1 / 0).advise(*case(), "en")["source"] == "template"


@pytest.mark.parametrize("lang", T)
def test_templates_pass_the_same_checks(lang):
    row, result = case()
    f = facts(row, result, lang)
    from src.assistant import template
    assert "412" in " ".join(template(f, lang)["call"])
    # the worked example must pass the checks it teaches
    reasons, answer = EXAMPLE[lang]
    assert problems(answer, {"values": {"amt": "950", "score": 97}, "reasons": reasons}, lang) == []
    low = Assistant().advise(*case(amt=41, uid_tx_last_1h=0, uid_tx_last_24h=0, card_risk=0.02, address_missing=0, ip_hidden=0, c1=1, c2=1, c6=1, c11=1), lang)
    assert low["yes"] is None and low["safety"] is None
