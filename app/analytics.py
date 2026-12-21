"""Trend, spike-detection and map aggregates for the dashboard."""
import pandas as pd

from db import effective_label_sql

SPIKE_Z = 2.0        # alert when this week's count is >= 2 standard deviations above usual
BASELINE_WEEKS = 8   # "usual" = mean of the previous 8 weeks
MIN_COUNT = 5        # ignore tiny counts


def load(con):
    df = pd.read_sql_query(
        f"SELECT id, created_at, source, state, status, review_flag, llm_reviewed, team, "
        f"{effective_label_sql()} AS issue FROM complaints", con)
    if df.empty:
        return df
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["created_at"])
    df["week"] = df["created_at"].dt.to_period("W-SUN").dt.start_time
    return df


def weekly(df):
    """Complaints per week and issue; weeks with no complaints are filled with 0."""
    if df.empty:
        return pd.DataFrame()
    wk = df.pivot_table(index="week", columns="issue", values="id", aggfunc="count", fill_value=0).sort_index()
    full = pd.date_range(wk.index.min(), wk.index.max(), freq="7D")
    return wk.reindex(full, fill_value=0)


def select(df, period):
    """history = the CFPB test complaints loaded by s08 (Jul-Dec 2025); live = web and API submissions."""
    if df.empty:
        return df
    return df[df["source"] == "batch"] if period == "history" else df[df["source"] != "batch"]


def spikes(wk):
    """Rolling z-score of each issue's weekly count against its previous BASELINE_WEEKS weeks."""
    out = []
    if wk.empty or len(wk) <= 3:
        return out
    for issue in wk.columns:
        s = wk[issue]
        base = s.shift(1).rolling(BASELINE_WEEKS, min_periods=3)
        mean, std = base.mean(), base.std().clip(lower=1.0)
        z = (s - mean) / std
        for week, zz in z.items():
            if pd.notna(zz) and zz >= SPIKE_Z and s[week] >= MIN_COUNT:
                out.append({"week": week.strftime("%Y-%m-%d"), "issue": issue, "count": int(s[week]),
                            "baseline": float(mean[week]), "z": float(zz)})
    return sorted(out, key=lambda a: a["week"], reverse=True)


def by_state(df):
    if df.empty or df["state"].isna().all():
        return {}
    return df.dropna(subset=["state"]).groupby("state")["id"].count().to_dict()


def summary(df):
    if df.empty:
        return {"total": 0, "pending": 0, "corrected": 0, "llm_share": 0.0}
    return {"total": int(len(df)), "pending": int((df["status"] == "pending").sum()),
            "corrected": int((df["status"] == "corrected").sum()),
            "llm_share": float(df["llm_reviewed"].mean())}


def by_team(df):
    if df.empty or "team" not in df or df["team"].isna().all():
        return []
    g = df.dropna(subset=["team"]).groupby("team")
    out = [{"team": t, "total": int(len(d)), "pending": int((d["status"] == "pending").sum())} for t, d in g]
    return sorted(out, key=lambda r: -r["total"])


def map_points(df):
    """Per state: number of complaints, the most common issue and how many wait for review (map hover text)."""
    if df.empty or df["state"].isna().all():
        return {}
    out = {}
    for st, g in df.dropna(subset=["state"]).groupby("state"):
        top = g["issue"].value_counts()
        out[st] = {"count": int(len(g)), "top_issue": top.index[0], "top_share": float(top.iloc[0] / len(g)),
                   "pending": int((g["status"] == "pending").sum())}
    return out
