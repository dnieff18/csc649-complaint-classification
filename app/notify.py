"""Notifications. Both channels are free and optional; a failed message never blocks classification.

Telegram: set TELEGRAM_BOT_TOKEN (and TELEGRAM_CHAT_ID for the staff alert chat).
  The same bot also runs the public chatbot (telegram_bot.py).
  @BotFather -> /newbot -> copy the token; send any message to your bot, then open
  https://api.telegram.org/bot<TOKEN>/getUpdates and copy "chat":{"id": ...}.
Email (for consumers): set SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASS and optionally SMTP_FROM.
  With Gmail, use an App Password (Google Account -> Security -> App passwords).
"""
import os
import smtplib
from email.message import EmailMessage

import requests

REASONS = {"llm_none": "Gemini said none of the top-3 issues fits",
           "llm_invalid": "Gemini gave no valid answer",
           "disagree_low_conf": "low confidence and the two models disagree"}


def token():
    return os.environ.get("TELEGRAM_BOT_TOKEN")


def enabled():
    """Staff alerts are on when the bot token and the staff chat id are both set."""
    return bool(token() and os.environ.get("TELEGRAM_CHAT_ID"))


def email_enabled():
    return bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASS"))


def send(text, chat_id=None):
    """Telegram message to chat_id (default: the staff chat). Returns (ok, message); never raises."""
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not (token() and chat_id):
        return False, "Telegram not configured"
    try:
        r = requests.post(f"https://api.telegram.org/bot{token()}/sendMessage",
                          json={"chat_id": chat_id, "text": text[:4000]}, timeout=10)
        return r.ok, ("sent" if r.ok else r.text[:200])
    except Exception as e:
        return False, str(e)[:200]


def send_email(to, subject, body):
    """Plain-text email through SMTP. Returns (ok, message)."""
    if not (to and email_enabled()):
        return False, "email not configured"
    try:
        msg = EmailMessage()
        msg["From"] = os.environ.get("SMTP_FROM", os.environ["SMTP_USER"])
        msg["To"], msg["Subject"] = to, subject
        msg.set_content(body)
        with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", 587)), timeout=15) as s:
            s.starttls()
            s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"])
            s.send_message(msg)
        return True, "sent"
    except Exception as e:
        return False, str(e)[:200]


def review_message(cid, row, base_url):
    return (f"⚠️ Complaint #{cid} needs human review\n"
            f"Reason: {REASONS.get(row['review_reason'], row['review_reason'] or '-')}\n"
            f"Encoder: {row['bert_label']} ({row['confidence'] * 100:.0f}%)\n"
            f"Gemini: {row['llm_label'] or '-'}\n"
            f"Team: {row['team'] or '-'} · State: {row['state'] or '-'}\n"
            f"Open: {base_url}review/{cid}")


def routed_message(cid, row):
    return (f"📥 New complaint #{cid} routed to {row['team']}\n"
            f"Issue: {row['final_label']} ({row['confidence'] * 100:.0f}% encoder confidence)")


def receipt_email(row, base_url):
    return ("We received your complaint",
            f"Thank you. We received your complaint on {row['created_at']} (UTC).\n\n"
            f"Tracking code: {row['tracking_code']}\n"
            f"Suggested issue: {row['final_label']}\n"
            f"Handled by: {row['team']}\n"
            f"Status: {'being checked by our staff' if row['status'] == 'pending' else 'received and routed'}\n\n"
            f"Check the status any time: {base_url}status/{row['tracking_code']}\n\n"
            "This is a student prototype (CSC649). It suggests an issue category only; it does not give financial advice.")


def reviewed_email(row, base_url):
    return (f"Update on complaint {row['tracking_code']}",
            f"Our staff have reviewed your complaint.\n\n"
            f"Issue: {row['corrected_label'] or row['final_label']}\n"
            f"Handled by: {row['team']}\n\n"
            f"Status page: {base_url}status/{row['tracking_code']}")


def spike_message(alerts):
    lines = ["📈 Complaint spike alert"]
    for a in alerts:
        lines.append(f"• {a['issue']}: {a['count']} complaints in week of {a['week']} "
                     f"(usual {a['baseline']:.0f}, z = {a['z']:.1f})")
    return "\n".join(lines)


def public_update_message(view):
    return (f"Update on your complaint {view['code']}\n"
            f"Issue: {view['issue']}\n"
            f"Handled by: {view['team']}\n"
            f"Status: {view['status']}")
