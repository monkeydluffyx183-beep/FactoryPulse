"""Optional Streamlit console; the zero-dependency console is factorypulse.web."""

import os

import streamlit as st

from factorypulse.storage import SQLiteStorage

st.set_page_config(page_title="FactoryPulse", layout="wide")
st.title("FactoryPulse · Fleet console")
st.caption("Optional Streamlit adapter. The default local console runs with python -m factorypulse.web.")
storage = SQLiteStorage(os.environ.get("SQLITE_PATH", "factorypulse.db"))
machines = storage.list_machines()
st.metric("Registered assets", len(machines))
for machine in machines:
    predictions = storage.list_predictions(machine.machine_id, 1)
    prediction = predictions[0] if predictions else None
    st.subheader(machine.machine_id)
    st.write(f"{machine.asset_type} · {machine.location}")
    if prediction:
        st.metric(
            "Health", f"{prediction.health_score:.1f}/100" if prediction.health_score is not None else "–"
        )
        st.metric("RUL", f"{prediction.rul_hours:.1f} h" if prediction.rul_hours is not None else "–")
    st.write("Open alerts:", len(storage.list_alerts(machine.machine_id, status="open")))
st.subheader("Alert queue")
for alert in storage.list_alerts(limit=20):
    st.write(f"**{alert.machine_id}** · {alert.severity} · {alert.message}")
