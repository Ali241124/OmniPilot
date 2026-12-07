"""Streamlit front end for the Phase-8 control plane.

Talks to the FastAPI app's HTTP endpoints (default
`http://127.0.0.1:8377`), so the approval queue, run state and task
audit trail are the same objects the API owns. Run it like:

    # terminal 1 — the control plane
    ./.venv/Scripts/python -m omnipilot.ui.api

    # terminal 2 — the UI
    ./.venv/Scripts/streamlit run omnipilot/ui/app.py

Layout:
    1. Start a task
    2. Approvals queue (a task blocked on a human decision, if any)
    3. Task list + a rich detail view that shows the actual *answer*:
       the final report summary, the collected data (task `context`),
       and a per-step trace with each step's result.
"""
from __future__ import annotations

import json
import os

import httpx
import streamlit as st

API = os.environ.get("OMNIPILOT_API", "http://127.0.0.1:8377")

st.set_page_config(page_title="OmniPilot", layout="wide")
st.title("OmniPilot")
st.caption("Local, autonomous computer-use agent — plan · execute · verify · approve.")

# ---- key/value helpers --------------------------------------------------

# Context keys that are audit records, not collected output.
INTERNAL_CONTEXT = {"approvals", "denied"}


def _short(v, n=300) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + " …"


def _collected(detail) -> dict:
    """The task's answer, as data: every context entry that isn't an
    internal audit record."""
    ctx = detail.get("context") or {}
    return {k: v for k, v in ctx.items() if k not in INTERNAL_CONTEXT}


def _render_detail(detail: dict) -> None:
    """The rich view: headline answer, collected data, step trace, audit."""

    # -- headline answer ------------------------------------------------------
    rep = detail.get("report")
    if rep:
        ok = rep.get("succeeded")
        badge = "✅ succeeded" if ok else "❌ not succeeded"
        status = rep.get("status", "?")
        st.markdown(f"#### Result — **{status}**  {badge}")
        if rep.get("summary"):
            st.markdown(f"> {rep['summary']}")
    else:
        status = detail.get("status", "running")
        st.markdown(f"#### Running — **{status}**")

    # -- collected data (the actual output) ------------------------------------
    collected = _collected(detail)
    if collected:
        with st.expander("📄 Collected data / answer", expanded=True):
            for k, v in collected.items():
                st.markdown(f"**{k}**")
                if isinstance(v, (dict, list)):
                    st.json(v)
                else:
                    st.code(_short(v))

    # -- per-step trace --------------------------------------------------------
    steps = detail.get("steps") or []
    if steps:
        st.markdown("#### Step trace")
        icons = {"done": "✅", "failed": "❌", "skipped": "⏭️",
                 "running": "🏃", "pending": "· "}
        for s in steps:
            ic = icons.get(s.get("status"), "· ")
            res = s.get("result")
            tail = f"  →  {_short(res, 120)}" if res else ""
            st.markdown(f"{ic} **#{s.get('index')}** ({s.get('surface')}) "
                       f"{s.get('description')}{tail}")
            if s.get("error"):
                st.caption(f"   ⚠ {s['error']}")

    # -- audit ------------------------------------------------------------------
    if detail.get("approvals"):
        with st.expander(f"Approvals ({len(detail['approvals'])})"):
            for a in detail["approvals"]:
                st.markdown(f"· step #{a.get('step')}: **{a.get('decision')}**"
                            + (f" — {a['note']}" if a.get("note") else ""))
    if detail.get("denied"):
        with st.expander(f"Denied by safety policy ({len(detail['denied'])})"):
            for dn in detail["denied"]:
                st.markdown(f"· step #{dn.get('step')}: {dn.get('reason')}")
    if detail.get("plan_note"):
        st.caption(f"planner: {detail['plan_note']}")


# ---- start a task --------------------------------------------------------
with st.container(border=True):
    st.subheader("1 · Start a task")
    c1, c2, c3 = st.columns([3, 2, 2])
    instruction = c1.text_area("Instruction",
                               placeholder="Visit example.com and note the title")
    live = c2.toggle("Live desktop input", value=False)
    headed = c2.toggle("Show browser window", value=False)
    with c3:
        verify = st.toggle("Verify steps", value=True)
        max_steps = st.number_input("Action budget", 1, 100, 25)
        max_retries = st.number_input("Retries / step", 0, 5, 2)

    if st.button("▶  Start", type="primary", disabled=not instruction.strip()):
        with httpx.Client(timeout=30) as client:
            r = client.post(f"{API}/tasks", json={
                "instruction": instruction,
                "live": live, "headed": headed, "verify": verify,
                "max_steps": int(max_steps), "max_retries": int(max_retries),
            })
        if r.status_code == 202:
            st.session_state.started = r.json()["task_id"]
            st.toast("Task started")
        else:
            st.error(f"start failed: {r.status_code} {r.text}")

# ---- approvals queue -----------------------------------------------------
with httpx.Client(timeout=10) as client:
    try:
        r = client.get(f"{API}/pending")
        pending = r.json()["pending"] if r.status_code == 200 else []
    except httpx.HTTPError:
        st.error("Control plane unreachable — is `python -m omnipilot.ui.api` running?")
        st.stop()

if pending:
    with st.container(border=True):
        st.subheader(f"2 · Approvals — {len(pending)} waiting")
        for q in pending:
            st.markdown(f"**{q['task_id']}** — step #{q['step_index']} "
                       f"({q['step_surface']})")
            st.code(q["step_description"])
            st.caption(q["reason"])
            a1, a2, _ = st.columns([1, 1, 3])
            if a1.button("Approve", key=f"ok-{q['task_id']}-{q['step_index']}"):
                with httpx.Client(timeout=10) as client:
                    client.post(f"{API}/tasks/{q['task_id']}/approve",
                                json={"approved": True, "note": "ui"})
                st.rerun()
            if a2.button("Decline", key=f"no-{q['task_id']}-{q['step_index']}"):
                with httpx.Client(timeout=10) as client:
                    client.post(f"{API}/tasks/{q['task_id']}/decline",
                                json={"approved": False, "note": "ui"})
                st.rerun()

# ---- task list + detail ----------------------------------------------------
with httpx.Client(timeout=10) as client:
    r = client.get(f"{API}/tasks", params={"limit": 25})
    tasks = r.json()["tasks"] if r.status_code == 200 else []

st.subheader("3 · Tasks")

if not tasks:
    st.info("No tasks yet — start one above.")
else:
    status_of = {t["task_id"]: t.get("status", "?") for t in tasks}

    def _label(tid):
        dot = "🔵 " if next((t for t in tasks if t["task_id"] == tid), {}).get("live") \
            else "⚪ "
        return f"{dot}{tid} — {status_of.get(tid, '?')}"

    default = 0
    started = st.session_state.get("started")
    if started and started in status_of:
        default = list(status_of).index(started)
    sel = st.selectbox("Inspect task", list(status_of), index=default,
                       format_func=_label)

    # Stop button only when the selected task is live.
    sel_live = next((t for t in tasks if t["task_id"] == sel), {})
    if sel_live.get("live"):
        if st.button("⏹  Stop this task", key=f"stop-{sel}"):
            with httpx.Client(timeout=10) as client:
                s = client.post(f"{API}/tasks/{sel}/stop")
            st.toast("stop requested" if s.status_code == 202
                     else f"stop failed: {s.status_code}")

    with httpx.Client(timeout=10) as client:
        d = client.get(f"{API}/tasks/{sel}")
    detail = d.json() if d.status_code == 200 else {}

    if not detail:
        st.warning("No detail for this task (its state file is gone, but it is "
                   "listed). It likely finished and was cleaned up.")
    else:
        _render_detail(detail)

st.caption("Dry-run is the default. Live desktop input must be enabled at start "
           "and is still asked for, step by step.")
