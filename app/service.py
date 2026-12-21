"""Shared actions used by the web pages, the REST API and the Telegram chatbot,
so every channel classifies, stores and notifies in exactly the same way."""
import db
import notify
from common import team_for


def classify_and_store(pipe, narrative, source, base_url, state=None, external_id=None, contact_email=None,
                       contact=None):
    """Classify with the cascade, save, alert staff if it needs review, and email a receipt if asked."""
    res = pipe.predict(narrative)
    con = db.connect()
    code = db.new_tracking_code()
    cid = db.insert(con, narrative=narrative, result=res, source=source, state=state, external_id=external_id,
                    contact_email=contact_email, tracking_code=code, contact=contact)
    row = db.get(con, cid)
    res.update(id=cid, status=row["status"], tracking_code=code, notified=False, emailed=False)
    if row["review_flag"]:
        res["notified"] = notify.send(notify.review_message(cid, row, base_url))[0]
    if contact_email:
        res["emailed"] = notify.send_email(contact_email, *notify.receipt_email(row, base_url))[0]
    con.close()
    return res


def review_and_notify(cid, label, reviewer, base_url):
    """Record a staff decision, then tell the consumer by email and/or Telegram if we have a contact.
    Returns (status, told) where told lists the channels used."""
    con = db.connect()
    status = db.review(con, cid, label, reviewer, team=team_for(label))
    told = []
    if status:
        row = db.get(con, cid)
        if row["contact_email"] and notify.send_email(row["contact_email"], *notify.reviewed_email(row, base_url))[0]:
            told.append("email")
        if row["contact"] and notify.send(notify.public_update_message(db.public_view(row)), chat_id=row["contact"])[0]:
            told.append("Telegram")
    con.close()
    return status, told
