"""Phishing link detector demo. Run: python -m streamlit run app.py"""
import re, math
from collections import Counter
import pandas as pd
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

WORDS = ["login", "signin", "verify", "update", "secure", "account", "bank",
         "confirm", "password", "paypal", "free"]

def clean_link(url):
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower())

def clues(url):
    host = re.split(r"[/?#]", url)[0]
    is_ip = bool(re.match(r"^(\d{1,3}\.){3}\d{1,3}(:\d+)?$", host))
    n = max(len(host), 1)
    return {
        "length": len(url), "host_length": len(host), "path_length": len(url) - len(host),
        "dots": url.count("."), "hyphens": url.count("-"), "slashes": url.count("/"),
        "digits": sum(c.isdigit() for c in url), "has_at": int("@" in url),
        "ip_address": int(is_ip), "risky_words": sum(w in url for w in WORDS),
        "questions": url.count("?"), "equals": url.count("="), "percent": url.count("%"),
        "subdomains": 0 if is_ip else max(host.count(".") - 1, 0),
        "host_digits": sum(c.isdigit() for c in host) / n,
        "host_hyphens": host.count("-"),
        "randomness": -sum(k / n * math.log2(k / n) for k in Counter(host).values()),
        "common_ending": int(host.split(":")[0].endswith((".com", ".org", ".net", ".edu", ".gov", ".in"))),
    }

@st.cache_resource(show_spinner="Training the neural network, please wait a few minutes...")
def train_model():
    data = pd.read_csv("archive.zip")
    data = data[data["type"].isin(["phishing", "benign"])].drop_duplicates(subset="url")
    X = pd.DataFrame([clues(clean_link(u)) for u in data["url"].astype(str)])
    y = (data["type"] == "phishing").astype(int).reset_index(drop=True)
    # Repeat phishing links so both kinds are equally common during training
    phishing = y[y == 1].index
    extra = y[y == 1].sample(int((y == 0).sum()) - len(phishing), replace=True, random_state=42).index
    order = pd.Series(list(y.index) + list(extra)).sample(frac=1, random_state=42).values
    model = make_pipeline(StandardScaler(), MLPClassifier((64, 32), batch_size=512,
                          max_iter=30, early_stopping=True, random_state=42))
    return model.fit(X.iloc[order], y.iloc[order])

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
    score = float(model.predict_proba(pd.DataFrame([found]))[0][1])
    if score >= 0.8:
        st.error("🚨 High risk: this link looks suspicious")
    elif score >= 0.5:
        st.warning("⚠️ Medium risk: this link looks suspicious")
    else:
        st.success("✅ No strong warning signs (this does not prove it is safe)")
    st.progress(score, text=f"Phishing score: {score * 100:.0f} out of 100")

    st.subheader("What's in this link")
    a, b, c = st.columns(3)
    a.metric("Length", found["length"])
    b.metric("Slashes", found["slashes"])
    c.metric("Risky words", found["risky_words"])
    with st.expander("See all clues"):
        shown = {k: str(round(v, 2)) for k, v in found.items()}
        st.table(pd.DataFrame({"clue": list(shown), "value": list(shown.values())}))

with st.expander("💡 How does it work?"):
    st.write("The app measures 18 clues in the link. A neural network, "
             "trained on real and phishing links, turns them into a score.")

st.caption("Student research project. In testing the neural network missed about 20% of phishing "
           "links and wrongly flagged about 21% of real ones. The dataset has known bias.")
