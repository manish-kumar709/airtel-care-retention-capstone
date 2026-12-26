"""E4: the care console. Run: streamlit run app.py   (offline, no key, no network, no public address)"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer


@st.cache_resource
def load_store():
    """Build the chunk store once, using the configuration selected in Part E2."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    return Store(choice["strategy"]), choice


store, choice = load_store()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel Care Desk")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked: " + decision
    else:
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

for item in st.session_state.history:
    st.sidebar.markdown("**%s**  \n%s" % (item["question"] or "(empty)", item["outcome"]))
    st.sidebar.divider()
