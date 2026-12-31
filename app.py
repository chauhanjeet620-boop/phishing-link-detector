"""TrustCheck: scam and phishing checker. Run: python -m streamlit run app.py"""
import re, math
from collections import Counter
from difflib import get_close_matches
import pandas as pd
import numpy as np
import cv2
from urllib.parse import urlparse, parse_qs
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

KNOWN = ["google.com", "google.co.in", "youtube.com", "facebook.com", "instagram.com",
         "whatsapp.com", "amazon.com", "amazon.in", "flipkart.com", "paypal.com", "paytm.com",
         "microsoft.com", "apple.com", "netflix.com", "linkedin.com", "github.com",
         "wikipedia.org", "snapchat.com", "pinterest.com", "irctc.co.in"]

def lookalikes(link):
    """Up to two well-known sites that this link seems to imitate."""
    host = re.split(r"[/?#]", clean_link(link))[0].split("@")[-1].split(":")[0]
    if any(host == k or host.endswith("." + k) for k in KNOWN):
        return []  # it really is on a known site
    swap = lambda t: t.replace("0", "o").replace("1", "l").replace("rn", "m").replace("vv", "w")
    words = {swap(w) for w in re.split(r"[.\-]", host) if len(w) >= 4}
    names = {k: k.split(".")[0] for k in KNOWN}
    found = [k for k, name in names.items() if any(
        w == name or (len(name) >= 5 and (w.startswith(name) or get_close_matches(w, [name], cutoff=0.8)))
        for w in words)]
    return found[:2]

SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "is.gd", "t.ly", "rb.gy", "shorturl.at", "goo.su", "ow.ly"]
ODD_ENDINGS = (".xyz", ".top", ".click", ".icu", ".buzz", ".cfd", ".sbs", ".vip", ".work", ".loan", ".tk", ".ml")

def sms_signs(message):
    """Common warning signs in a scam SMS. These are fixed rules, not the neural network."""
    text = message.lower()
    links = [x.rstrip(".,;:!)") for x in re.findall(
        r"(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", text)]
    signs = []
    for link in links:
        host = re.split(r"[/?#]", clean_link(link))[0]
        if host in SHORTENERS:
            signs.append(f"Short link ({host}) hides where it really goes")
        if host.endswith(ODD_ENDINGS):
            signs.append(f"Unusual website ending: {host}")
        if re.match(r"^(\d{1,3}\.){3}\d{1,3}", host):
            signs.append("Link is a number address")
        if ".apk" in link:
            signs.append("Link downloads an app file (.apk). Do not install it")
        if link.startswith("http://"):
            signs.append("Link does not use https")
        for site in lookalikes(link):
            signs.append(f"Website name looks like a copy of {site}")
    rules = [
        (r"urgent|immediately|today|within \d+|expire|last chance|tonight", "Rushes you to act"),
        (r"block|suspend|deactivat|freez|disconnect", "Threatens to block or cut off something"),
        (r"won|winner|lottery|prize|reward|cashback|refund|free|claim|bonus", "Promises money or a gift"),
        (r"kyc|pan card|aadhaar|password|cvv|(?<!not )(?<!never )(share|send|enter)( your| the)? (otp|pin)",
         "Asks about private details"),
        (r"credited|fund|loan approved|withdraw", "Talks about money you did not ask for"),
    ]
    signs += [note for pattern, note in rules if re.search(r"\b(?:" + pattern + ")", text)]
    return list(dict.fromkeys(signs)), links

def read_qr(file_bytes):
    """Returns the text hidden in a QR picture, or an empty string."""
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return ""
    bordered = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    return cv2.QRCodeDetector().detectAndDecode(bordered)[0]

def show_qr(content):
    if content.lower().startswith("upi://"):
        info = {k: v[0] for k, v in parse_qs(urlparse(content).query).items()}
        card("#ffd166", "💸", "This is a UPI payment code", "Scanning it is for SENDING money.")
        st.write("**Pays to:**")
        st.code(info.get("pa", "not shown"))
        st.write("**Name written in the code** (anyone can type any name):")
        st.code(info.get("pn", "not shown"))
        if info.get("am"):
            st.write("**Amount already filled in:**")
            st.code("Rs " + info["am"])
        st.error("You never need to enter your UPI PIN to receive money.")
        return
    st.write("**Hidden inside this QR code:**")
    st.code(content)
    if not re.match(r"^(https?://|www\.)", content.lower()):
        st.info("This is not a web link or a UPI payment code.")
        return
    signs = sms_signs(content)[0]
    verdict, score = judge(content)
    result(verdict == "Looks safe" and not signs)
    if score is not None:
        st.progress(score, text=f"Neural network phishing score: {score * 100:.0f} out of 100")
    for sign in signs:
        st.write("🔸 " + sign)

def email_signs(sender, body):
    """Fixed rules for common warning signs in a fake email."""
    signs, _ = sms_signs(body)
    sender = sender.strip().lower()
    text = body.lower()
    if "@" in sender:
        domain = sender.split("@")[-1].strip("> ")
        for site in lookalikes(domain):
            signs.append(f"Sender's address looks like a copy of {site}")
        if domain in ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com"] and re.search(
                r"bank|kyc|account|support team|income tax|customer care", text):
            signs.append(f"Claims to be official but comes from a free {domain} address")
        if domain.endswith(ODD_ENDINGS):
            signs.append(f"Sender uses an unusual ending: {domain}")
    if re.search(r"dear (customer|user|sir|madam|member|account holder)", text):
        signs.append("Does not use your name")
    if re.search(r"\.(exe|scr|apk|js|bat|zip|html?)\b(?!/)", re.sub(r"https?://\S+", "", text)):
        signs.append("Mentions a risky type of attachment")
    return list(dict.fromkeys(signs))

ANSWERS = [
    (r"lost|deducted|debited|money gone|scammed|fraud happened",
     "Act fast. Call your bank, then call 1930. Keep screenshots and report at cybercrime.gov.in."),
    (r"clicked|opened the link|tapped",
     "Close the page. Don't type anything or install anything. If you typed a password, change it now. "
     "If you gave bank details, call your bank."),
    (r"otp|pin|cvv|password",
     "Don't share your OTP, PIN, CVV or password with anyone, even someone who says they are from your bank."),
    (r"qr|upi",
     "Don't enter your UPI PIN to receive money. Entering your PIN after scanning sends money."),
    (r"apk|install|app|screen",
     "Don't install apps from links in messages, and don't share your screen with a caller."),
    (r"kyc|blocked|suspend",
     "Don't use the link in the message. Check with your bank using its official app, website or branch."),
    (r"lottery|prize|won|reward|cashback|refund",
     "Don't pay a fee or share details to claim a prize or refund you did not expect."),
    (r"job|work from home|invest|profit|task",
     "Don't pay money to get a job, and be very wary of promises of quick or guaranteed profit."),
    (r"police|arrest|cbi|customs|parcel",
     "Police do not arrest people over a video call. Don't pay. Hang up, tell your family and call 1930."),
    (r"report|complain|1930|help",
     "Call 1930 for money fraud in India, or report at cybercrime.gov.in."),
    (r"link|website|phishing|safe|avoid|not do|don't",
     "Don't tap links in unexpected messages. Don't trust a message only because it shows a company's name. "
     "Don't act in a hurry."),
]

def reply(question):
    for pattern, answer in ANSWERS:
        if re.search(r"\b(?:" + pattern + r")", question.lower()):
            return answer
    return "I don't know that one. Try asking about OTP, QR codes, KYC messages, or what to do after clicking."

def judge(link):
    """Returns (verdict, model score or None). The verdict is Looks safe or Not safe."""
    link = link.strip()
    if " " in link:
        return "Not a link", None
    url = clean_link(link)
    host = re.split(r"[/?#]", url)[0].split("@")[-1].split(":")[0]
    if host in KNOWN + ["youtu.be", "en.wikipedia.org"] and "@" not in url.split("/")[0]:
        return "Looks safe", None
    if lookalikes(link) or host in SHORTENERS or host.endswith(ODD_ENDINGS):
        return "Not safe", None
    if "/" not in url.rstrip("/"):
        # The model is biased for bare website names, so fixed rules decide these
        return ("Not safe" if warning_signs(clues(url)) else "Looks safe"), None
    score = float(model.predict_proba(pd.DataFrame([clues(url)]))[0][1])
    return ("Not safe" if score >= 0.5 else "Looks safe"), score

def warning_signs(found):
    checks = [(found["risky_words"], "Contains words often used in scams"),
              (found["ip_address"], "Uses a number address instead of a name"),
              (found["has_at"], "Contains an @ symbol"),
              (found["host_hyphens"] >= 2, "Many hyphens in the website name"),
              (found["subdomains"] >= 2, "Many parts before the main name"),
              (found["length"] > 75, "Very long link")]
    return [text for hit, text in checks if hit]

def result(safe):
    if safe:
        card("#06d6a0", "✅", "Looks safe", "This is an estimate, not a guarantee.")
    else:
        card("#ff4d6d", "🚨", "Not safe", "Do not open it, reply or share any details.")

def card(colour, icon, title, note):
    st.markdown(f'<div class="card" style="border-color:{colour}"><div class="big">{icon}</div>'
                f'<h3 style="color:{colour}">{title}</h3><p>{note}</p></div>', unsafe_allow_html=True)

st.set_page_config(page_title="TrustCheck", page_icon="✅")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');
.stApp {background-color:#030806; color:#d7ffe9;
  background-image:linear-gradient(rgba(0,255,136,.05) 1px, transparent 1px),
                   linear-gradient(90deg, rgba(0,255,136,.05) 1px, transparent 1px);
  background-size:32px 32px;}
header[data-testid="stHeader"] {background:transparent;}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button p
  {font-family:'Share Tech Mono', monospace; color:#d7ffe9;}
.hero {border:1px solid #00ff88; border-radius:6px; padding:1.4rem; margin-bottom:1rem;
       background:#06130d; box-shadow:0 0 24px rgba(0,255,136,.25); overflow:hidden;}
.hero h1 {color:#00ff88; margin:0; padding:0; font-size:3rem; text-shadow:0 0 12px #00ff88;}
.status {color:#00ff88; font-family:'Share Tech Mono', monospace; font-size:.8rem;}
.scanline {height:2px; margin-top:.8rem; background:linear-gradient(90deg,transparent,#00ff88,transparent);
           animation:scan 2.5s linear infinite;}
@keyframes scan {from {transform:translateX(-100%);} to {transform:translateX(100%);}}
[role="tablist"] {display:flex; flex-wrap:wrap; gap:.4rem; height:auto !important; overflow:visible !important;}
[role="tab"] {border:1px solid #14532d !important; border-radius:4px; padding:.4rem .8rem !important;
              background:#06130d; height:auto !important; margin:0 !important;}
[role="tab"][aria-selected="true"] {background:#063d24; border-color:#00ff88 !important;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display:none;}
.stButton button, .stDownloadButton button {background:#06130d; border:1px solid #00ff88; border-radius:4px;}
.stButton button:hover {background:#00ff88;}
.stButton button:hover p {color:#030806;}
.card {text-align:center; border:1px solid; border-radius:6px; padding:1.2rem; margin:1rem 0; background:#06130d;}
.big {font-size:2.8rem;}
textarea, input {background:#06130d !important; color:#00ff88 !important;
                 font-family:'Share Tech Mono', monospace !important;}
[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] {background:#06130d; border-radius:6px;}
code, pre {white-space:pre-wrap !important; word-break:break-all !important;}
@media (max-width: 640px) {
  .block-container {padding:3.5rem .8rem 2rem !important;}
  .hero {padding:1rem .8rem;}
  .hero h1 {font-size:2rem;}
  [role="tablist"] {display:grid !important; grid-template-columns:1fr 1fr;}
  [role="tab"] {justify-content:center; min-height:44px;}
  .stButton, .stButton button, .stDownloadButton button {width:100% !important;}
  input, textarea {font-size:16px !important;}
}
.scanline {margin-bottom:-.6rem;}
[role="tab"]::after, [role="tablist"]::after, [role="tablist"]::before {display:none !important;}
[role="tab"], [role="tablist"], [data-testid="stTabs"] div {box-shadow:none !important; border-bottom-color:#14532d !important;}
[data-testid="stTabs"] [class*="SelectionIndicator"], [data-testid="stTabs"] [role="presentation"] {display:none !important;}
@media (max-width: 640px) {
  .hero {padding:.8rem;}
  .hero p {margin-bottom:0;}
  .stElementContainer, .element-container {width:100% !important;}
  .stButton, .stButton > div, .stButton button, [data-testid="stButton"] button {width:100% !important;}
}
[data-testid="stChatInput"] > div {background:#06130d !important; border-color:#14532d !important;}
[data-testid="stChatInput"] div, [data-testid="stChatInput"] textarea {background:#06130d !important;}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><div class="status">● SYSTEM ONLINE // CYBER THREAT SCANNER</div>'
            '<h1>&gt;_ TrustCheck</h1><p>Analyse links, QR codes, messages and emails before you trust them.</p>'
            '<div class="scanline"></div></div>', unsafe_allow_html=True)

model = train_model()
history = st.session_state.setdefault("history", [])
scan, qr, msg, helptab, chat, about = st.tabs(["Scan link", "Scan QR", "Check message", "Help", "Chat", "Research"])

with scan:
    link = st.text_input("Link to check", key="link")
    if st.button("🔍 Scan link", type="primary") and link.strip():
        verdict, score = judge(link)
        guesses = [] if verdict != "Not safe" else lookalikes(link)
        if guesses:
            st.error("🕵️ This looks like it may be copying a well-known site.")
            st.write("**Did you mean " + " or ".join(f"`{g}`" for g in guesses) + "?**")
            st.caption("Type the address yourself instead of tapping a link you were sent.")
        if verdict == "Not a link":
            st.info("Please paste only the link, without spaces.")
        else:
            result(verdict == "Looks safe")
            found = clues(clean_link(link))
            if verdict == "Not safe":
                for sign in warning_signs(found):
                    st.write("🔸 " + sign)
            if score is not None:
                st.progress(score, text=f"Neural network phishing score: {score * 100:.0f} out of 100")
            with st.expander("See link clues"):
                st.table(pd.DataFrame({"clue": list(found), "value": [str(round(v, 2)) for v in found.values()]}))
            history.append({"link": link, "result": verdict})
    if history:
        st.subheader("Your recent scans")
        st.table(pd.DataFrame(history[-5:][::-1]))

with qr:
    st.write("**Would you scan this? Check it first.** Nothing inside the code is opened or paid.")
    picture = st.file_uploader("Upload a picture of a QR code", type=["png", "jpg", "jpeg"])
    if picture:
        st.image(picture, width=220)
        content = read_qr(picture.getvalue())
        if content:
            show_qr(content)
        else:
            st.warning("I couldn't read a QR code. Crop the picture close to the code and try again.")

with msg:
    st.write("For SMS and email. Remove names and private numbers first.")
    sender = st.text_input("Sender's email address (leave empty for SMS)")
    body = st.text_area("Paste the message")
    if st.button("📩 Check message", type="primary") and body.strip():
        signs = email_signs(sender, body)
        result(not signs)
        for sign in signs:
            st.write("🔸 " + sign)
        st.caption("This check uses fixed English-word rules, not the neural network.")
        st.info("Lost money or shared details in India? Call 1930 quickly or visit cybercrime.gov.in, "
                "and contact your bank.")

with helptab:
    st.subheader("What happened?")
    case = st.radio("Choose one", ["I only received it", "I clicked the link",
                                   "I shared details or lost money"], index=None)
    steps = {
        "I only received it": ["Don't reply or click.", "Take a screenshot.", "Block and report the sender."],
        "I clicked the link": ["Close the page.", "Don't enter or install anything.",
                               "Change any password you typed, using the real website."],
        "I shared details or lost money": ["Call your bank now.", "Call 1930.",
                                           "Keep screenshots and report at cybercrime.gov.in."],
    }
    for number, step in enumerate(steps.get(case, []), 1):
        st.write(f"{number}. {step}")

with chat:
    st.write("Ask about staying safe. Answers are pre-written. Don't type private details.")
    talk = st.session_state.setdefault("talk", [])
    question = st.chat_input("Type your question")
    if question:
        talk.append((question, reply(question)))
    for asked, answer in talk[-5:]:
        with st.chat_message("user"):
            st.write(asked)
        with st.chat_message("assistant"):
            st.write(answer)

with about:
    st.write("Three models were tested with 18 link clues. Lower is better.")
    results = pd.DataFrame({"Missed phishing %": [25.6, 22.6, 19.7], "False alarms %": [15.8, 19.4, 20.5]},
                           index=["Random Forest", "XGBoost", "Neural network"])
    st.table(results.astype(str))
    st.bar_chart(results, stack=False)
    st.write("This website uses the neural network.")
    st.subheader("Dataset bias we found")
    st.write("Links with no slash: 23.1% of phishing links, but only 0.1% of real ones. "
             "A model can use this as a shortcut.")
    st.write("Fairer test (only links with a slash): the neural network missed 28.3% of phishing "
             "and wrongly flagged 23.9% of real links.")
