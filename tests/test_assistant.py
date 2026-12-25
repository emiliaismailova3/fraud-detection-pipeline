"""The assistant shows an LLM answer only when it passes the checks."""
import pytest

from src.api.main import ExplainRequest, explainer, to_explainable
from src.assistant import PER_MINUTE, T, Assistant, facts, problems

BAD_TX = dict(amt=412, uid_prev_mean_amt=41, uid_prev_max_amt=61, uid_tx_last_1h=5, uid_tx_last_24h=5, uid_prev_tx=10, card_risk=0.2, address_missing=1, ip_hidden=1, c1=20, c2=20, c6=15, c11=15, c13=0, c14=0)
GOOD = {"why": "Məbləğ adi ödənişdən 10 dəfə böyükdür və IP ünvanı gizlidir.", "call": ["Salam, bankdan zəng edirik.", "Kartınızla 412 USD ödəniş edilir, bunu siz edirsiniz?"],
        "yes": "Ödənişi buraxın.", "no": "Ödənişi ləğv edin və kartı bloklayın."}


def case(**change):
    row = to_explainable(ExplainRequest(**{**BAD_TX, **change}))
    return row, explainer.explain(row)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")


def test_good_answer_is_shown_and_cached(key):
    calls = []
    a = Assistant(lambda f, lang, k: calls.append(1) or dict(GOOD))
    assert a.advise(*case(), "az")["source"] == "ai" and a.advise(*case(), "az")["why"] == GOOD["why"]
    assert len(calls) == 1


@pytest.mark.parametrize("change", [
    {"why": "Məbləğ adi ödənişdən 57 dəfə böyükdür."},                  # invented number
    {"call": ["Zəhmət olmasa, SMS kodunu deyin."]},                     # asks for a secret
    {"why": "Сумма намного больше обычной, это очень подозрительный платёж для клиента."},   # wrong language
    {"call": ["Riskiniz 99-dur, bunu siz etmisiniz?"]},                 # tells the client the score
    {"call": []}, {"yes": None},
])
def test_bad_answer_is_replaced_by_the_template(key, change):
    out = Assistant(lambda f, lang, k: {**GOOD, **change}).advise(*case(), "az")
    assert out["source"] == "template" and "412" in " ".join(out["call"])


def test_failure_limit_and_missing_key(key, monkeypatch):
    def broken(*_):
        raise TimeoutError
    assert Assistant(broken).advise(*case(), "ru")["source"] == "template"
    a = Assistant(lambda f, lang, k: dict(GOOD))
    assert [a.advise(*case(amt=412 + i), "az")["source"] for i in range(PER_MINUTE + 1)][-1] == "template"
    monkeypatch.delenv("GROQ_API_KEY")
    assert Assistant(lambda *_: 1 / 0).advise(*case(), "en")["source"] == "template"


@pytest.mark.parametrize("lang", T)
def test_templates_pass_the_same_checks(lang):
    row, result = case()
    f = facts(row, result, lang)
    from src.assistant import template
    assert problems(template(f, lang), f, lang) == []
    low = Assistant().advise(*case(amt=41, uid_tx_last_1h=0, uid_tx_last_24h=0, card_risk=0.02, address_missing=0, ip_hidden=0, c1=1, c2=1, c6=1, c11=1), lang)
    assert low["yes"] is None and low["safety"] is None
