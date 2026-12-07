"""Streamlit front end for the Phase-8 control plane.

Talks to the FastAPI app's HTTP endpoints (default
`http://127.0.0.1:8377`), so the approval queue, run state and task
audit trail are the same objects the API owns. Run it like:

    # terminal 1 — the control plane
    ./.venv/Scripts/python -m omnipilot.ui.api

    # terminal 2 — the UI
    ./.venv/Scripts/streamlit run omnipilot/ui/app.py

The page polls every few seconds; while a task is waiting for a human,
its question shows in the approvals panel with Approve / Decline
buttons.
"""
from __future__ import annotations

import os
import time

import httpx
import streamlit as st

API = os.environ.get("OMNIPILOT_API", "http://127.0.0.1:8377")

st.set_page_config(page_title="OmniPilot", layout="wide")
st.title("OmniPilot — task control & approvals")

# ---- start a task -------------------------------------------------------
with st.container(border=True):
    st.subheader("Start a task")
    c1, c2, c3 = st.columns(3)
    instruction = c1.text_area("instruction",
                               placeholder="Visit example.com and note the title")
    live = c2.toggle("Live desktop input", value=False)
    headed = c2.toggle("Show browser window", value=False)
    verify = c3.toggle("Verify steps", value=True)
    with c3:
        max_steps = st.number_input("Action budget", 1, 100, 25)
        max_retries = st.number_input("Retries / step", 0, 5, 2)

    if st.button("▶  Start", type="primary",
                 disabled=not instruction.strip()):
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

# ---- pending approvals ----------------------------------------------------
with httpx.Client(timeout=10) as client:
    try:
        r = client.get(f"{API}/pending")
        pending = r.json()["pending"] if r.status_code == 200 else []
    except httpx.HTTPError:
        st.error("control plane unreachable — is `python -m omnipilot.ui.api` "
                 "running?")
        st.stop()

if pending:
    with st.container(border=True):
        st.subheader(f"⚠  {len(pending)} task(s) waiting for your approval")
        for q in pending:
            st.markdown(f"**{q['task_id']}** — step #{q['step_index']} "
                       f"({q['step_surface']})")
            st.code(q["step_description"])
            st.caption(q["reason"])
            a1, a2 = st.columns([1, 1, 3])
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

# ---- task list ------------------------------------------------------------
with httpx.Client(timeout=10) as client:
    r = client.get(f"{API}/tasks", params={"limit": 25})
    tasks = r.json()["tasks"] if r.status_code == 200 else []

st.subheader("Tasks")
if not tasks:
    st.info("No tasks yet.")

sel = st.session_state.get("started")
for row in tasks:
    tag = "🔵" if row.get("live") else "⚪"
    st.markdown(f"{tag} **{row['task_id']}** · {row['status']} — "
                f"{row['instruction'][:70]}")
    if row["task_id"] == sel or st.radio("inspect", [row["task_id"]],
                                         key=f"insp-{row['task_id']}"):
        with httpx.Client(timeout=10) as client:
            d = client.get(f"{API}/tasks/{row['task_id']}")
        detail = d.json() if d.status_code == 200 else {}
        if detail.get("report"):
            rep = detail["report"]
            ok = "✅ succeeded" if rep["succeeded"] else "❌ not succeeded"
            st.markdown(f"status: **{rep['status']}** — {ok}")
            st.caption(rep.get("summary", ""))
        for s in detail.get("steps", []):
            icon = {"done": "✅", "failed": "❌", "skipped": "⏭️",
                    "running": "🏃"}.get(s["status"], "·")
            st.markdown(f"  {icon} #{s['index']} ({s['surface']}) "
                       f"{s['description']}")
        if detail.get("approvals"):
            st.markdown("**Approvals:**")
            for a in detail["approvals"]:
                st.markdown(f"  · step #{a['step']}: {a['decision']} "
                            f"— {a.get('note', '')}")
        if detail.get("denied"):
            st.markdown("**Denied by safety policy:**")
            for dn in detail["denied"]:
                st.markdown(f"  · step #{dn['step']}: {dn['reason']}")

    # stop button for live tasks
    if row.get("live"):
        if st.button("⏹ Stop", key=f"stop-{row['task_id']}"):
            with httpx.Client(timeout=10) as client:
                s = client.post(f"{API}/tasks/{row['task_id']}/stop")
            st.toast("stop requested" if s.status_code == 202 else
                     f"stop failed: {s.status_code}")

st.caption("Dry-run is the default. Live desktop input requires the "
           "run to be started with the Live toggle — and will still be "
           "asked for approval step by step.")
