"""Complaint helper for consumers: checks a narrative for details that staff usually need,
before the complaint is submitted. Simple rules always run (fast, free, no data leaves the server);
Gemini adds one short, specific tip when a key is set and the consumer asks for it."""
import json
import re

COMPANY_WORDS = re.compile(
    r"\b(bank|equifax|experian|transunion|credit union|lender|servicer|collector|collection agency|"
    r"capital one|chase|wells fargo|citi|discover|synchrony|navient|paypal|cash app|zelle|venmo|"
    r"inc\.?|llc|corp\.?|company)\b", re.I)
DATE_WORDS = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}|\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
    r"\b(19|20)\d{2}\b|\[DATE\]|XX/XX/", re.I)
MONEY_WORDS = re.compile(r"\$\s?\d|\b\d+(\.\d{2})?\s?(dollars|usd)\b|\{\$", re.I)
OUTCOME_WORDS = re.compile(
    r"\b(i want|i would like|i request|i am requesting|please|remove|delete|correct|fix|refund|reimburse|"
    r"update|close|cancel|stop)\b", re.I)
ACTION_WORDS = re.compile(r"\b(called|contacted|emailed|wrote|disputed|sent a letter|complained|spoke)\b", re.I)


def rule_check(text):
    """Returns a list of {"item", "ok", "tip"} for the checklist shown on the form."""
    t = text or ""
    checks = [
        ("Company named", bool(COMPANY_WORDS.search(t)),
         "Name the company involved (for example the bank, credit bureau or debt collector)."),
        ("Dates given", bool(DATE_WORDS.search(t)),
         "Say when it happened (approximate dates are fine)."),
        ("Amounts given", bool(MONEY_WORDS.search(t)),
         "If money is involved, give the amount."),
        ("Steps already taken", bool(ACTION_WORDS.search(t)),
         "Say what you already did, for example if you called or disputed it."),
        ("Outcome you want", bool(OUTCOME_WORDS.search(t)),
         "Say what you want the company to do (for example correct the report or refund a fee)."),
        ("Enough detail", len(t.split()) >= 60,
         "Add a little more detail: what happened, in what order."),
    ]
    return [{"item": a, "ok": ok, "tip": tip} for a, ok, tip in checks]


def score(checks):
    return round(100 * sum(c["ok"] for c in checks) / len(checks))


def gemini_tip(client, model, text):
    """One short, specific suggestion from Gemini (or None). The consumer's text is already in the
    form; nothing is stored here."""
    if client is None:
        return None
    prompt = ("A consumer is writing a complaint about a financial product to a regulator. "
              "In ONE short sentence (max 30 words), name the single most important missing detail that "
              "would help staff handle it. Do not give financial or legal advice. If nothing important is "
              "missing, reply exactly: Looks complete.\n\nComplaint:\n" + text[:3000])
    try:
        resp = client.models.generate_content(
            model=model, contents=prompt,
            config={"response_mime_type": "application/json",
                    "response_schema": {"type": "OBJECT", "properties": {"tip": {"type": "STRING"}},
                                        "required": ["tip"]}})
        return json.loads(resp.text).get("tip")
    except Exception:
        return None
