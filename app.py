"""Phishing link detector demo. Run: python -m streamlit run app.py"""
import re
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

def clean_link(url):
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower())

def clues(url):
    host = re.split(r"[/?#]", url)[0]
    return {
        "length": len(url),
        "host_length": len(host),
        "dots": url.count("."),
        "hyphens": url.count("-"),
        "digits": sum(ch.isdigit() for ch in url),
        "slashes": url.count("/"),
        "has_at": int("@" in url),
        "ip_address": int(bool(re.match(r"^(\d{1,3}\.){3}\d{1,3}(:\d+)?$", host))),
        "risky_words": sum(w in url for w in ["login", "verify", "update", "secure", "account", "bank"]),
    }

@st.cache_resource(show_spinner="Training the model, please wait a few minutes...")
def train_model():
    data = pd.read_csv("archive.zip")
    data["y"] = data["type"].map({"phishing": 1, "benign": 0})
    data = data.dropna(subset=["url", "y"]).drop_duplicates(subset="url")
    X = pd.DataFrame([clues(clean_link(u)) for u in data["url"].astype(str)])
    model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42,
                                   n_jobs=-1, class_weight="balanced")
    return model.fit(X, data["y"].astype(int))

def use_example(text):
    st.session_state["link"] = text

st.set_page_config(page_title="Phishing Link Detector", page_icon="🛡️")
st.title("🛡️ Phishing Link Detector")
st.write("**Can you trust that link?** Paste it below. It is never opened.")

model = train_model()

st.write("Try an example:")
left, right = st.columns(2)
left.button("📘 Wikipedia page", on_click=use_example,
            args=("en.wikipedia.org/wiki/Computer",))
right.button("🎣 Made-up trap", on_click=use_example,
             args=("secure-login-verify.account-update.example.com/bank",))

link = st.text_input("Link to check", key="link")
clicked = st.button("🔍 Check link", type="primary")
bare = "/" not in clean_link(link).rstrip("/")

if clicked and " " in link.strip():
    st.warning("That is not a link. Please paste a link without spaces.")
elif clicked and link.strip() and bare:
    st.warning("I can't judge a website name on its own. The training data is biased for these links.")
elif clicked and link.strip():
    found = clues(clean_link(link))
    score = model.predict_proba(pd.DataFrame([found]))[0][1]
    if score >= 0.8:
        st.error("🚨 High risk: this link looks suspicious")
    elif score >= 0.5:
        st.warning("⚠️ Medium risk: this link looks suspicious")
    else:
        st.success("✅ No strong warning signs (this does not prove it is safe)")
    st.progress(float(score), text=f"Phishing score: {score * 100:.0f} out of 100")

    st.subheader("What's in this link")
    a, b, c = st.columns(3)
    a.metric("Length", found["length"])
    b.metric("Slashes", found["slashes"])
    c.metric("Risky words", found["risky_words"])
    with st.expander("See all clues"):
        st.table(pd.DataFrame({"clue": list(found), "value": list(found.values())}))

with st.expander("💡 How does it work?"):
    st.write("The app counts nine clues in the link. A Random Forest model, "
             "trained on real and phishing links, turns them into a score.")

st.caption("Student research project. In testing it missed about 23% of phishing links "
           "and wrongly flagged about 19% of real ones. The dataset has known bias.")
