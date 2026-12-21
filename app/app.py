"""Flask prototype v4 - Consumer Financial Complaint Issue Classification using a
Confidence-Based ModernBERT-LLM Cascade.

Public pages (anyone):
        /            consumer portal: complaint helper (checklist), submit, tracking code, email receipt
        /status      consumer checks a complaint by tracking code
        /how-it-works  plain-language explanation of the three stages and the test results
        Telegram bot the same for Telegram users (telegram_bot.py, started with the app)
Staff pages (password sign-in when STAFF_PASSWORD is set):
        /staff       staff classify a complaint (shows encoder, LLM and routing details)
        /review      staff review queue (human-in-the-loop), /review/<id> to confirm or correct,
                     with a Gemini case summary and suggested next step
        /dashboard   weekly trends per issue, spike alerts, complaints by US state (map)
        /api-docs    how other systems call the REST API
REST:   POST /api/classify          {"narrative": "...", "state": "CA", "external_id": "..."}
        GET  /api/complaints        ?status=pending&limit=50
        POST /api/complaints/<id>/review   {"label": "...", "reviewer": "..."}
        GET  /api/stats             weekly counts + spike alerts
        GET  /export/corrections.csv  staff-corrected labels for retraining
Run from the project root:  python app/app.py   then open http://127.0.0.1:5000
"""
import hmac
import io
import json
import os
import secrets
import sys
import time
from collections import defaultdict, deque
from functools import wraps

import pandas as pd
from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template, request, session,
                   url_for)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analytics  # noqa: E402
import completeness  # noqa: E402
import db  # noqa: E402
import notify  # noqa: E402
import service  # noqa: E402
import telegram_bot  # noqa: E402
from common import gemini_summarize  # noqa: E402
import config as C  # noqa: E402
from pipeline import CascadePipeline  # noqa: E402

US_STATES = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
             "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
             "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA",
             "WV", "WI", "WY", "PR"]

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET") or secrets.token_hex(32)
pipe = CascadePipeline()


SYSTEM_NAME = "Consumer Financial Complaint Issue Classification using a Confidence-Based ModernBERT–LLM Cascade"


def load_results():
    """Headline test results for the home and How-it-works pages (from s06). Missing file -> empty."""
    path = os.path.join(C.RES_DIR, "summary.json")
    out = {}
    if not os.path.exists(path):
        return out
    try:
        s = json.load(open(path))
        rows = {r["model"]: r for r in s.get("test_main", [])}
        enc = next((r for m, r in rows.items() if "(stage 1)" in m), None)
        cas = next((r for m, r in rows.items() if "(chosen)" in m), None)
        base = rows.get("TF-IDF + LogReg")
        if enc:
            out["encoder_f1"], out["encoder_acc"] = enc["macro_f1"], enc["accuracy"]
        if cas:
            out["cascade_f1"], out["cascade_acc"] = cas["macro_f1"], cas["accuracy"]
            out["to_llm"], out["to_staff"] = cas.get("deferral_rate"), cas.get("human_review_rate")
        if base:
            out["baseline_f1"] = base["macro_f1"]
    except Exception:
        pass
    return out


RESULTS = load_results()

# ------------------------------------------------------------------ staff sign-in and rate limits
# Leave STAFF_PASSWORD unset on your own laptop (no sign-in). Set it before the site is made public:
# then consumers only see the public pages, and staff pages need the password.
STAFF_PASSWORD = os.environ.get("STAFF_PASSWORD")
PUBLIC_ENDPOINTS = {"submit", "status", "how", "login", "logout", "static", "plotly_js"}
API_ENDPOINTS = {"api_classify", "api_complaints", "api_review", "api_stats"}
_hits = defaultdict(deque)


def client_ip():
    return request.headers.get("CF-Connecting-IP") or request.headers.get("X-Forwarded-For", "").split(",")[0].strip() \
        or request.remote_addr or "?"


def too_many(kind, limit, window_s):
    """Simple in-memory rate limit per visitor (protects the Gemini quota when the site is public)."""
    q, now = _hits[(kind, client_ip())], time.time()
    while q and now - q[0] > window_s:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


def is_staff():
    return STAFF_PASSWORD is None or session.get("staff") is True


@app.before_request
def guard_staff_pages():
    ep = request.endpoint
    if ep is None or ep in PUBLIC_ENDPOINTS or ep in API_ENDPOINTS or is_staff():
        return None
    return redirect(url_for("login", next=request.path))


@app.route("/login", methods=["GET", "POST"])
def login():
    if STAFF_PASSWORD is None:
        return redirect(url_for("index"))
    nxt = request.values.get("next") or url_for("index")
    if not nxt.startswith("/") or nxt.startswith("//"):
        nxt = url_for("index")
    if request.method == "POST":
        if too_many("login", 10, 600):
            flash("Too many attempts. Please wait a few minutes.", "error")
        elif hmac.compare_digest(request.form.get("password", ""), STAFF_PASSWORD):
            session.clear()
            session["staff"] = True
            session["name"] = request.form.get("name", "").strip()[:40] or "staff"
            return redirect(nxt)
        else:
            flash("Wrong password.", "error")
    return render_template("login.html", next=nxt)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("submit"))


@app.context_processor
def inject_globals():
    """Values every page can use: the system name, settings and the review-queue count for the menu."""
    try:
        pending = db.connect().execute("SELECT COUNT(*) FROM complaints WHERE status='pending'").fetchone()[0]
    except Exception:
        pending = 0
    return {"system_name": SYSTEM_NAME, "pending_count": pending, "tau": pipe.tau, "review_tau": C.REVIEW_TAU,
            "encoder_name": pipe.encoder_name, "n_labels": len(pipe.labels), "results": RESULTS,
            "llm_on": pipe.client is not None, "staff": is_staff(), "login_on": STAFF_PASSWORD is not None,
            "staff_name": session.get("name"), "telegram_on": notify.enabled(), "email_on": notify.email_enabled(),
            "bot_on": telegram_bot.RUNNING, "bot_username": os.environ.get("TELEGRAM_BOT_USERNAME")}


def require_api_key(f):
    """Callers send X-API-Key when API_KEY is set. When staff sign-in is on, the API needs a key or a staff session."""
    @wraps(f)
    def inner(*a, **k):
        key = os.environ.get("API_KEY")
        if key and hmac.compare_digest(request.headers.get("X-API-Key", ""), key):
            return f(*a, **k)
        if STAFF_PASSWORD is not None and session.get("staff") is True:
            return f(*a, **k)
        if key or STAFF_PASSWORD is not None:
            return jsonify({"error": "invalid or missing X-API-Key"}), 401
        return f(*a, **k)
    return inner


def classify_and_store(narrative, source, state=None, external_id=None, contact_email=None):
    return service.classify_and_store(pipe, narrative, source, request.host_url, state=state,
                                      external_id=external_id, contact_email=contact_email)


# ------------------------------------------------------------------ consumer portal
@app.route("/", methods=["GET", "POST"])
def submit():
    """Consumers write a complaint, get a checklist of missing details, then submit it."""
    text = request.form.get("narrative", "").strip()
    state = request.form.get("state") or ""
    email = request.form.get("email", "").strip()
    checks, tip, result = None, None, None
    if request.method == "POST":
        checks = completeness.rule_check(text)
        if request.form.get("action") == "check":
            if request.form.get("ai_tip") and not (STAFF_PASSWORD is not None and too_many("tip", 10, 600)):
                tip = completeness.gemini_tip(pipe.client, C.GEMINI_MODEL, text)
        elif len(text) < 30:
            flash("Please describe the problem in at least 30 characters.", "error")
        elif not request.form.get("consent"):
            flash("Please confirm that your complaint has no account numbers or ID numbers.", "error")
        elif STAFF_PASSWORD is not None and too_many("public", 5, 600):
            flash("You have sent several complaints in a short time. Please try again in a few minutes.", "error")
        else:
            result = classify_and_store(text, "public", state or None, contact_email=email or None)
    return render_template("submit.html", text=text, state=state, email=email, states=US_STATES, checks=checks,
                           score=completeness.score(checks) if checks else None, tip=tip, result=result,
                           email_on=notify.email_enabled(), ai_on=pipe.client is not None)


@app.route("/how-it-works")
def how():
    return render_template("how.html", labels=pipe.labels)


@app.route("/status", methods=["GET", "POST"])
@app.route("/status/<code>")
def status(code=None):
    code = code or request.form.get("code") or request.args.get("code")
    row = db.by_tracking(db.connect(), code) if code else None
    if code and row is None:
        flash("No complaint found with that tracking code.", "error")
    return render_template("status.html", row=row, code=code or "")


# ------------------------------------------------------------------ web pages
@app.route("/staff", methods=["GET", "POST"])
def index():
    result, text, state = None, "", ""
    if request.method == "POST":
        text = request.form.get("narrative", "").strip()
        state = request.form.get("state") or None
        if len(text) < 30:
            flash("Please enter a complaint narrative of at least 30 characters.", "error")
        else:
            result = classify_and_store(text, "staff", state)
    con = db.connect()
    recent = con.execute("SELECT * FROM complaints WHERE source != 'batch' ORDER BY id DESC LIMIT 10").fetchall()
    return render_template("index.html", result=result, text=text, state=state or "", states=US_STATES,
                           recent=recent, tau=pipe.tau, telegram=notify.enabled(), encoder=pipe.encoder_name,
                           review_tau=C.REVIEW_TAU)


@app.route("/review")
def review_queue():
    con = db.connect()
    per = 50
    total = con.execute("SELECT COUNT(*) FROM complaints WHERE status='pending'").fetchone()[0]
    pages = max(1, (total + per - 1) // per)
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    pending = con.execute("SELECT * FROM complaints WHERE status='pending' ORDER BY id DESC LIMIT ? OFFSET ?",
                          (per, (page - 1) * per)).fetchall()
    done = con.execute("SELECT * FROM complaints WHERE status IN ('confirmed','corrected') "
                       "ORDER BY reviewed_at DESC LIMIT 20").fetchall()
    n_corr = con.execute("SELECT COUNT(*) FROM complaints WHERE status='corrected'").fetchone()[0]
    return render_template("review.html", pending=pending, done=done, n_corr=n_corr, reasons=notify.REASONS,
                           total=total, page=page, pages=pages, first=(page - 1) * per + 1 if total else 0,
                           last=(page - 1) * per + len(pending))


@app.route("/review/<int:cid>", methods=["GET", "POST"])
def review_item(cid):
    con = db.connect()
    row = db.get(con, cid)
    if row is None:
        abort(404)
    if request.method == "POST":
        label = request.form.get("label")
        if label not in pipe.labels:
            flash("Choose one of the listed issues.", "error")
        else:
            reviewer = request.form.get("reviewer", "").strip() or session.get("name") or "staff"
            status, told = service.review_and_notify(cid, label, reviewer, request.host_url)
            flash(f"Complaint #{cid} {status}." + (f" The consumer was told by {' and '.join(told)}." if told else ""), "ok")
            return redirect(url_for("review_queue"))
    return render_template("review_item.html", row=row, labels=pipe.labels, reasons=notify.REASONS,
                           encoder=pipe.encoder_name)


@app.route("/review/<int:cid>/summary", methods=["POST"])
def review_summary(cid):
    """Gemini writes a short case summary and one suggested next step for the officer (saved, made once)."""
    con = db.connect()
    row = db.get(con, cid)
    if row is None:
        abort(404)
    if pipe.client is None:
        flash("The AI summary needs GEMINI_API_KEY.", "error")
    else:
        summ, nxt = gemini_summarize(pipe.client, row["narrative"], row["corrected_label"] or row["final_label"])
        if summ:
            db.save_summary(con, cid, summ, nxt)
        else:
            flash("Gemini did not answer. Please try again in a minute.", "error")
    return redirect(url_for("review_item", cid=cid))


@app.route("/dashboard")
def dashboard():
    con = db.connect()
    every = analytics.load(con)
    has_history = not every.empty and (every["source"] == "batch").any()
    period = request.args.get("period") or ("history" if has_history else "live")
    df = analytics.select(every, period)
    wk = analytics.weekly(df)
    alerts = analytics.spikes(wk)
    chart = {"weeks": [w.strftime("%Y-%m-%d") for w in wk.index],
             "series": {c: wk[c].astype(int).tolist() for c in wk.columns}} if not wk.empty else None
    return render_template("dashboard.html", kpi=analytics.summary(df), chart=json.dumps(chart),
                           states=json.dumps(analytics.map_points(df)), alerts=alerts[:15],
                           z=analytics.SPIKE_Z, base=analytics.BASELINE_WEEKS, telegram=notify.enabled(),
                           period=period, teams=analytics.by_team(df))


@app.route("/alerts/notify", methods=["POST"])
def alerts_notify():
    period = request.form.get("period", "history")
    df = analytics.select(analytics.load(db.connect()), period)
    alerts = analytics.spikes(analytics.weekly(df))[:5]
    if not alerts:
        flash("No spikes to report.", "ok")
    else:
        ok, msg = notify.send(notify.spike_message(alerts))
        flash("Spike alert sent to Telegram." if ok else f"Telegram not sent: {msg}", "ok" if ok else "error")
    return redirect(url_for("dashboard", period=period))


@app.route("/plotly.js")
def plotly_js():
    """Serve Plotly from the installed Python package, so the dashboard works offline."""
    from plotly.offline import get_plotlyjs
    return Response(get_plotlyjs(), mimetype="application/javascript",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.route("/api-docs")
def api_docs():
    return render_template("api_docs.html", labels=pipe.labels, needs_key=bool(os.environ.get("API_KEY")))


@app.route("/export/corrections.csv")
def export_corrections():
    con = db.connect()
    df = pd.read_sql_query("SELECT id, external_id, narrative, final_label AS model_label, corrected_label, review_reason, "
                           "status, reviewer, reviewed_at FROM complaints WHERE status IN "
                           "('confirmed','corrected')", con)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=corrections.csv"})


# ------------------------------------------------------------------ REST API
@app.post("/api/classify")
@require_api_key
def api_classify():
    body = request.get_json(silent=True) or {}
    text = str(body.get("narrative", "")).strip()
    if len(text) < 30:
        return jsonify({"error": "'narrative' must be at least 30 characters"}), 400
    res = classify_and_store(text, "api", body.get("state"), body.get("external_id"))
    return jsonify({k: res[k] for k in ("id", "final_label", "team", "confidence", "top3", "bert_label",
                                        "llm_reviewed", "llm_label", "review_flag", "review_reason", "status",
                                        "tracking_code", "tau", "total_s", "notified")})


@app.get("/api/complaints")
@require_api_key
def api_complaints():
    status = request.args.get("status")
    limit = min(int(request.args.get("limit", 50)), 500)
    con = db.connect()
    q, args = "SELECT * FROM complaints", []
    if status:
        q, args = q + " WHERE status = ?", [status]
    rows = con.execute(q + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
    return jsonify([dict(r) for r in rows])


@app.post("/api/complaints/<int:cid>/review")
@require_api_key
def api_review(cid):
    body = request.get_json(silent=True) or {}
    if body.get("label") not in pipe.labels:
        return jsonify({"error": "label must be one of the issue labels", "labels": pipe.labels}), 400
    status, _ = service.review_and_notify(cid, body["label"], body.get("reviewer", "api"), request.host_url)
    if status is None:
        return jsonify({"error": "not found"}), 404
    return jsonify({"id": cid, "status": status})


@app.get("/api/stats")
@require_api_key
def api_stats():
    period = request.args.get("period", "history")
    df = analytics.select(analytics.load(db.connect()), period)
    wk = analytics.weekly(df)
    return jsonify({"period": period, "summary": analytics.summary(df),
                    "weekly": {c: dict(zip([w.strftime("%Y-%m-%d") for w in wk.index], wk[c].astype(int).tolist()))
                               for c in wk.columns},
                    "spikes": analytics.spikes(wk), "by_state": analytics.by_state(df)})


def start_bot():
    """Start the public Telegram chatbot once (also works under gunicorn on Hugging Face)."""
    port = int(os.environ.get("PORT", 5000))
    base_url = os.environ.get("PUBLIC_BASE_URL", f"http://127.0.0.1:{port}/")
    if not base_url.endswith("/"):
        base_url += "/"
    if telegram_bot.start_in_background(pipe, base_url):
        print("Public Telegram chatbot started.")


if os.environ.get("START_BOT_ON_IMPORT") == "1":     # set in the Hugging Face Dockerfile (gunicorn, 1 worker)
    start_bot()

if __name__ == "__main__":
    start_bot()
    app.run(debug=False, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
