"""Demo screen for the phishing link project. Run: python -m streamlit run app.py"""
import re
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

def clean_link(url):
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower())

# Same clues as in the research code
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

st.set_page_config(page_title="Phishing Link Detector", page_icon="🛡️")
st.title("🛡️ Phishing Link Detector")
st.write("Paste a link below. It is only read as text and is never opened.")

model = train_model()
link = st.text_input("Link to check")

clicked = st.button("Check link", type="primary")
bare = "/" not in clean_link(link).rstrip("/")

if clicked and " " in link.strip():
    st.warning("That is not a link. Please paste a link without spaces.")
elif clicked and link.strip() and bare:
    st.warning("I can't judge a website name on its own. The training data is biased for these links.")
elif clicked and link.strip():
    features = clues(clean_link(link))
    score = model.predict_proba(pd.DataFrame([features]))[0][1]
    if score >= 0.5:
        st.error("⚠️ This link looks suspicious")
    else:
        st.success("No strong warning signs found (this does not prove it is safe)")
    st.write(f"Model's phishing score: {score * 100:.0f} out of 100")
    st.subheader("Clues found in this link")
    st.table(pd.DataFrame({"clue": list(features), "value": list(features.values())}))
    features = clues(clean_link(link))
    score = model.predict_proba(pd.DataFrame([features]))[0][1]
    if score >= 0.5:
        st.error("⚠️ This link looks suspicious")
    else:
        st.success("No strong warning signs found (this does not prove it is safe)")
    st.write(f"Model's phishing score: {score * 100:.0f} out of 100")
    st.subheader("Clues found in this link")
    st.table(pd.DataFrame({"clue": list(features), "value": list(features.values())}))

st.caption("Student research project. In testing it missed about 23% of phishing links "
           "and wrongly flagged about 19% of real ones.")
