"""AI assistant for the fraud analyst: explains one decision and drafts the call to the client.

The model decides, the LLM only words it. The LLM gets facts computed here (never free text from
the visitor), and its answer is shown only if it passes the checks in `problems`. Otherwise, or when
there is no key or the free limit is over, the analyst gets a template built from the same facts.
"""
import json
import os
import re
import time
import urllib.request
from collections import OrderedDict, deque

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("ASSISTANT_MODEL", "openai/gpt-oss-120b")
PER_MINUTE, PER_DAY, CACHE = 10, 400, 500
LANGS = {"az": "Azerbaijani", "ru": "Russian", "en": "English"}

SYSTEM = """You help a bank's fraud analyst. A machine-learning model has already decided about one card payment.
Write in simple, spoken {language}, short sentences, polite form of address. Return JSON with:
- why: 2-3 sentences for the analyst: why this payment looks suspicious. Start with the strongest fact.
- call: 2-3 sentences the analyst says to the client on the phone, one idea each: who is calling, which payment, one question whether the client made it.
- yes: one sentence, what the analyst does if the client confirms the payment.
- no: one sentence, what the analyst does if the client did not make it (cancel it, block the card, issue a new one).
Rules: use only the facts given and no other numbers. Say "probably" about facts marked as a guess. The model gives a risk score, not proof: never say the client or anyone is guilty.
Never tell the client the reasons or the risk score. Do not mention passwords, PIN, CVV or codes at all. No markdown."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["why", "call", "yes", "no"],
          "properties": {"why": {"type": "string"}, "call": {"type": "array", "items": {"type": "string"}},
                         "yes": {"type": "string"}, "no": {"type": "string"}}}

T = {
    "az": {
        "amount_big": "məbləğ müştərinin adi ödənişindən {ratio} dəfə böyükdür", "amount_first": "müqayisə üçün əvvəlki ödəniş yoxdur", "amount": "məbləğ {amt} USD-dir",
        "speed": "son 1 saatda {hour} ödəniş olub", "speed_day": "son 24 saatda {day} ödəniş olub", "testing": "oxşar ödənişlər təkrarlanır", "history_new": "müştəri yenidir", "history": "kart cəmi {days} gündür işlədilir",
        "time": "ödəniş müştəri üçün qeyri-adi saatdadır", "device_ip": "IP ünvanı gizlidir", "device": "cihaz məlumatı riski artırır", "email": "email məlumatı riski artırır",
        "address_missing": "ödəniş ünvanı yazılmayıb", "address": "ünvan məlumatı riski artırır", "card": "oxşar kartlarda fraud {card}%-dir", "product": "bu məhsul növündə fraud daha çoxdur",
        "linked": "karta, çox güman, təxminən {linked} fərqli ünvan və əlaqə bağlıdır", "card_past": "kartın əvvəlki ödənişləri, çox güman, azdır",
        "why": {"high": "Model bu ödənişi çox şübhəli sayır, risk {score}. Əsas səbəblər: {reasons}.", "medium": "Model bu ödənişdə bir az şübhə görür, risk {score}. Əsas səbəblər: {reasons}.", "low": "Model burada ciddi şübhə görmür, risk {score}."},
        "call": ["Salam, bankın təhlükəsizlik xidmətindən zəng edirik.", "Kartınızla {amt} USD ödəniş edilir. Bu ödənişi siz edirsiniz?"], "low_call": ["Zəng etmək lazım deyil, müştərini narahat etməyin."],
        "yes": "Ödənişi buraxın və müştəriyə təşəkkür edin.", "no": "Ödənişi ləğv edin, kartı bloklayın və yeni kart sifariş edin.",
        "safety": "Heç kimə PIN, CVV və SMS kodu deməyin. Bank bunları heç vaxt soruşmur."},
    "ru": {
        "amount_big": "сумма больше обычной для клиента в {ratio} раз", "amount_first": "прошлых платежей для сравнения нет", "amount": "сумма {amt} USD",
        "speed": "платежей за последний час: {hour}", "speed_day": "платежей за последние 24 часа: {day}", "testing": "похожие платежи повторяются", "history_new": "клиент новый", "history": "картой начали пользоваться недавно (дней: {days})",
        "time": "необычное для клиента время", "device_ip": "IP-адрес скрыт", "device": "данные об устройстве повышают риск", "email": "данные об email повышают риск",
        "address_missing": "адрес платежа не указан", "address": "данные об адресе повышают риск", "card": "мошенничество с похожими картами: {card}%", "product": "с этим типом товара мошенничество бывает чаще",
        "linked": "с картой, скорее всего, связано около {linked} разных адресов и контактов", "card_past": "прошлых платежей этой картой, скорее всего, мало",
        "why": {"high": "Модель считает этот платёж очень подозрительным, риск {score}. Главные причины: {reasons}.", "medium": "Модель видит в этом платеже небольшие подозрения, риск {score}. Главные причины: {reasons}.", "low": "Модель не видит здесь серьёзных подозрений, риск {score}."},
        "call": ["Здравствуйте, вам звонит служба безопасности банка.", "С вашей карты проходит платёж на {amt} USD. Это вы его делаете?"], "low_call": ["Звонить не нужно, не беспокойте клиента."],
        "yes": "Отпустите платёж и поблагодарите клиента.", "no": "Отмените платёж, заблокируйте карту и закажите новую.",
        "safety": "Никому не говорите PIN, CVV и код из SMS. Банк их никогда не спрашивает."},
    "en": {
        "amount_big": "the amount is {ratio} times the client's usual payment", "amount_first": "there is no earlier payment to compare with", "amount": "the amount is {amt} USD",
        "speed": "payments in the last hour: {hour}", "speed_day": "payments in the last 24 hours: {day}", "testing": "similar payments repeat", "history_new": "the client is new", "history": "the card is in use for a short time (days: {days})",
        "time": "the time is unusual for this client", "device_ip": "the IP address is hidden", "device": "the device data raises the risk", "email": "the email data raises the risk",
        "address_missing": "the billing address is missing", "address": "the address data raises the risk", "card": "fraud on similar cards is {card}%", "product": "fraud is more common with this kind of product",
        "linked": "the card probably has about {linked} different addresses and contacts", "card_past": "the card probably has few earlier payments",
        "why": {"high": "The model finds this payment very suspicious, risk {score}. Main reasons: {reasons}.", "medium": "The model sees some doubt in this payment, risk {score}. Main reasons: {reasons}.", "low": "The model sees no serious doubt here, risk {score}."},
        "call": ["Hello, this is the bank's security team.", "A payment of {amt} USD is being made with your card. Are you making it?"], "low_call": ["No call is needed, do not bother the client."],
        "yes": "Release the payment and thank the client.", "no": "Cancel the payment, block the card and order a new one.",
        "safety": "Never tell anyone your PIN, CVV or SMS code. The bank never asks for them."},
}


def tidy(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def facts(row: dict, result: dict, lang: str) -> dict:
    """Numbers and the three strongest reasons, already worded. Only this reaches the LLM."""
    t, mean = T[lang], row.get("uid_prev_mean_amt")
    ratio = row["amt"] / mean if mean else None
    v = {"amt": tidy(row["amt"]), "mean": tidy(mean) if mean else None, "ratio": tidy(round(ratio, 1) if ratio and ratio < 10 else round(ratio)) if ratio else None,
         "hour": int(row["uid_tx_last_1h"]), "day": int(row["uid_tx_last_24h"]), "days": int(row["d1"]) if row.get("d1") is not None else None,
         "card": tidy(round(row["card_risk"] * 100, 1)), "linked": int(max(row.get(c) or 0 for c in ("c1", "c2", "c6", "c11"))), "score": min(99, max(1, round(result["risk_score"] * 100)))}
    key = {"amount": "amount_first" if not mean else "amount_big" if ratio >= 2 else "amount", "speed": "speed" if v["hour"] else "speed_day",
           "history": "history" if row["uid_prev_tx"] and v["days"] is not None else "history_new", "device": "device_ip" if row["ip_hidden"] else "device",
           "address": "address_missing" if row["address_missing"] else "address"}
    up = [r["group"] for r in result["reasons"] if r["contribution"] > 0.1][:3]
    return {"values": v, "band": result["band"], "reasons": [t[key.get(g, g)].format(**v) for g in up]}


def template(f: dict, lang: str) -> dict:
    t, band = T[lang], f["band"]
    why = t["why"][band].format(score=f["values"]["score"], reasons="; ".join(f["reasons"]) or "-")
    if band == "low":
        return {"why": why, "call": t["low_call"], "yes": None, "no": None}
    return {"why": why, "call": [s.format(**f["values"]) for s in t["call"]], "yes": t["yes"], "no": t["no"]}


def problems(a: dict, f: dict, lang: str) -> list[str]:
    """Reasons not to show an LLM answer. An empty list means it may be shown."""
    if not (isinstance(a, dict) and isinstance(a.get("call"), list) and 1 <= len(a["call"]) <= 4 and all(isinstance(s, str) and s.strip() for s in [a.get("why"), a.get("yes"), a.get("no"), *a["call"]])):
        return ["shape"]
    text, call, found = " ".join([a["why"], a["yes"], a["no"], *a["call"]]), " ".join(a["call"]), []
    if len(text) > 1400:
        found.append("too long")
    known = set(re.findall(r"\d+", " ".join([*(str(x) for x in f["values"].values() if x is not None), *f["reasons"]]))) | {"1", "24", "100"}
    if set(re.findall(r"\d+", re.sub(r"(?<=\d)[ \u00a0\u202f,](?=\d{3}\b)", "", text))) - known:
        found.append("a number that is not in the facts")
    if re.search(r"\b(pin|cvv|cvc|otp|sms)\b|parol|şifrə|парол|пин-?код|password", text, re.I):
        found.append("asks about secrets")
    cyrillic = len(re.findall(r"[а-яё]", text, re.I))
    if (lang == "ru") != (cyrillic > 40) or (lang == "az" and not re.search("[əığşç]", text)):
        found.append("wrong language")
    if str(f["values"]["score"]) in re.findall(r"\d+", call) and str(f["values"]["score"]) not in re.findall(r"\d+", f["values"]["amt"]):
        found.append("tells the client the score")
    return found


def ask_llm(f: dict, lang: str, key: str) -> dict:
    user = {"decision": {"high": "hold the payment and call the client", "medium": "ask the client to confirm"}[f["band"]],
            "amount_usd": f["values"]["amt"], "risk_score_of_100": f["values"]["score"], "reasons_strongest_first": f["reasons"]}
    body = {"model": MODEL, "temperature": 0.3, "max_completion_tokens": 1500, "reasoning_effort": "low",
            "response_format": {"type": "json_schema", "json_schema": {"name": "advice", "strict": True, "schema": SCHEMA}},
            "messages": [{"role": "system", "content": SYSTEM.format(language=LANGS[lang])}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "fraud-detection-demo"})
    with urllib.request.urlopen(request, timeout=20) as r:
        return json.loads(json.load(r)["choices"][0]["message"]["content"])


class Assistant:
    def __init__(self, llm=ask_llm):
        self.llm, self.cache, self.calls = llm, OrderedDict(), deque()

    def allowed(self) -> bool:
        now = time.time()
        while self.calls and now - self.calls[0] > 86400:
            self.calls.popleft()
        return len(self.calls) < PER_DAY and sum(now - c < 60 for c in self.calls) < PER_MINUTE

    def advise(self, row: dict, result: dict, lang: str) -> dict:
        f = facts(row, result, lang)
        fixed = {"safety": T[lang]["safety"] if f["band"] != "low" else None}
        cached = self.cache.get(k := json.dumps([lang, f], sort_keys=True))
        if cached:
            return cached
        key = os.environ.get("GROQ_API_KEY")
        if key and f["band"] != "low":
            for _ in range(2):   # one more try when the answer fails the checks
                if not self.allowed():
                    break
                self.calls.append(time.time())
                try:
                    a = self.llm(f, lang, key)
                except Exception as e:   # the analyst still gets an answer
                    print("assistant: LLM failed:", type(e).__name__, getattr(e, "code", ""), flush=True)
                    break
                bad = problems(a, f, lang)
                if not bad:
                    out = {"source": "ai", "model": MODEL.split("/")[-1], **{x: a[x] for x in ("why", "call", "yes", "no")}, **fixed}
                    self.cache[k] = out
                    if len(self.cache) > CACHE:
                        self.cache.popitem(last=False)
                    return out
                print("assistant: answer rejected:", bad, flush=True)
        return {"source": "template", **template(f, lang), **fixed}
