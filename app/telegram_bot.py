"""Two-way Telegram chatbot for consumers (free Telegram Bot API, long polling).

A consumer sends a complaint to the bot; the bot classifies it with the same cascade, replies with a
tracking code, the issue and the team, and later sends an update when a staff member has reviewed it.
Commands:
  /start, /help          how to use the bot
  /status TRK-3F9A1C     status of one of your own complaints
  /mycomplaints          your last five complaints
Started automatically by app.py when TELEGRAM_BOT_TOKEN is set (set TELEGRAM_POLLING=0 to turn it off).
"""
import os
import threading
import time

import requests

import db
import notify
import service

RUNNING = False   # set when the polling thread starts (shown in the staff status strip)

WELCOME = ("Hello! This bot accepts consumer financial complaints (credit reports, debt collection, "
           "bank accounts, card purchases and payments).\n\n"
           "Describe your problem in your own words (at least 30 characters) and send it as one message. "
           "You will get a tracking code, the issue category and the team that handles it.\n\n"
           "Commands:\n/status - check your latest complaint\n/status TRK-123ABC - check a complaint by code\n/mycomplaints - your recent complaints\n\n"
           "Please do not send account numbers or other personal identifiers.")


class Bot:
    def __init__(self, pipe, base_url):
        self.pipe, self.base_url = pipe, base_url
        self.api = f"https://api.telegram.org/bot{notify.token()}"
        self.offset = None
        self.sent = {}            # chat id -> times of recent complaints (simple rate limit)

    def reply(self, chat_id, text):
        notify.send(text, chat_id=chat_id)

    def handle(self, msg):
        chat_id = str(msg["chat"]["id"])
        text = (msg.get("text") or "").strip()
        if chat_id == os.environ.get("TELEGRAM_CHAT_ID"):
            return self.reply(chat_id, "This is the staff alert chat. Consumers should message the bot directly.")
        if not text:
            return self.reply(chat_id, "Please send your complaint as a text message.")
        cmd = text.split()[0].lower().split("@")[0]
        if cmd in ("/start", "/help"):
            return self.reply(chat_id, WELCOME)
        if cmd == "/status":
            code = db.find_code(text[len(cmd):])
            con = db.connect()
            if code:
                row = db.by_tracking(con, code)
            else:                                             # "/status" alone: show the latest complaint
                row = con.execute("SELECT * FROM complaints WHERE contact = ? ORDER BY id DESC LIMIT 1",
                                  (chat_id,)).fetchone()
            con.close()
            if row is None and not code:
                return self.reply(chat_id, "You have not sent any complaints yet. Describe your problem in one "
                                           "message to start.")
            if row is None or row["contact"] != chat_id:      # people can only see their own complaints
                return self.reply(chat_id, "No complaint with that tracking code was found for this chat. "
                                           "Send /mycomplaints to see your tracking codes.")
            v = db.public_view(row)
            return self.reply(chat_id, f"{v['code']} (received {v['received']} UTC)\nIssue: {v['issue']}\n"
                                       f"Handled by: {v['team']}\nStatus: {v['status']}")
        if cmd == "/mycomplaints":
            con = db.connect()
            rows = con.execute("SELECT * FROM complaints WHERE contact = ? ORDER BY id DESC LIMIT 5",
                               (chat_id,)).fetchall()
            con.close()
            if not rows:
                return self.reply(chat_id, "You have not sent any complaints yet.")
            return self.reply(chat_id, "Your recent complaints:\n" + "\n".join(
                f"{r['tracking_code']}: {db.public_view(r)['status']}" for r in rows))
        if cmd.startswith("/"):
            return self.reply(chat_id, "Unknown command. Send /help to see what I can do.")
        now = time.time()
        recent = [t for t in self.sent.get(chat_id, []) if now - t < 3600]
        if len(recent) >= 10:                                   # protects the Gemini quota
            return self.reply(chat_id, "You have sent many complaints in the last hour. Please try again later.")
        if len(text) < 30:
            return self.reply(chat_id, "Please describe the problem in a bit more detail (at least 30 characters).")
        self.sent[chat_id] = recent + [now]
        self.reply(chat_id, "Thank you. Classifying your complaint…")
        res = service.classify_and_store(self.pipe, text, "telegram", self.base_url, contact=chat_id)
        extra = ("\nA staff member will check the issue category, and you will get an update here."
                 if res["review_flag"] else "")
        self.reply(chat_id, f"Your complaint has been received.\nTracking code: {res['tracking_code']}\n"
                            f"Issue: {res['final_label']}\nHandled by: {res.get('team') or '-'}{extra}\n\n"
                            "Send /status at any time to check it (or /status " + res["tracking_code"] + ").")

    def poll_once(self, timeout=25):
        params = {"timeout": timeout, "allowed_updates": '["message"]'}
        if self.offset is not None:
            params["offset"] = self.offset
        r = requests.get(f"{self.api}/getUpdates", params=params, timeout=timeout + 10)
        for upd in r.json().get("result", []):
            self.offset = upd["update_id"] + 1
            if "message" in upd:
                try:
                    self.handle(upd["message"])
                except Exception as e:                          # one bad message must not stop the bot
                    print("bot error:", e)

    def run(self):
        print("Telegram chatbot is running (long polling).")
        while True:
            try:
                self.poll_once()
            except Exception as e:
                print("Telegram polling error:", str(e)[:120])
                time.sleep(5)


def start_in_background(pipe, base_url):
    global RUNNING
    if not notify.token() or os.environ.get("TELEGRAM_POLLING", "1") == "0":
        return None
    t = threading.Thread(target=Bot(pipe, base_url).run, daemon=True)
    t.start()
    RUNNING = True
    return t
