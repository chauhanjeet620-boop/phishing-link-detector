"""TrustCheck: scam and phishing checker. Run: python -m streamlit run app.py"""
import re, math, json
import urllib.request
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
        card("#d97706", "💸", "This is a UPI payment code", "Scanning it is for SENDING money.")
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
        st.write("- " + sign)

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
    (r"example|types? of|kinds? of|common (fraud|scam)",
     "Common frauds: fake KYC or account-blocked messages; lottery and cashback offers; QR codes that take "
     "money instead of giving it; fake job or investment offers; callers posing as police or bank staff; "
     "and links that copy real websites."),
    (r"lost|deducted|debited|money gone|got scammed|been scammed",
     "Act fast. Call your bank, then call 1930. Keep screenshots and report at cybercrime.gov.in."),
    (r"hacked|someone (logged|using)|account taken",
     "Change the password from a device you trust, sign out of other devices and turn on two-step "
     "verification. If you can't get in, use the service's official account recovery."),
    (r"clicked|opened|tapped|pressed",
     "Close the page. Don't type or install anything. If you typed a password, change it using the real "
     "website. If you gave bank details, call your bank and 1930."),
    (r"blackmail\w*|threaten\w*|morph\w*|my (photo|video)s?",
     "Don't pay. Save the messages, block the person, tell someone you trust and report at "
     "cybercrime.gov.in or call 1930."),
    (r"otp|pin|cvv",
     "Never share your OTP, PIN or CVV with anyone, even someone who says they are from your bank."),
    (r"password|two step|2fa",
     "Use a long, different password for each account and turn on two-step verification. Never share passwords."),
    (r"qr|upi",
     "You don't need your UPI PIN to receive money. Entering it after scanning a code sends money."),
    (r"loan", "Check that a loan app is backed by a registered lender. Don't give it access to contacts or photos, "
     "and don't pay a fee to get a loan."),
    (r"apk|install|apps?|screen|anydesk",
     "Don't install apps from links in messages, and don't share your screen with a caller."),
    (r"kyc|blocked|suspend|bank",
     "Don't use the link or number in the message. Contact your bank through its official app, website or branch."),
    (r"lottery|prize|(you|i) (have )?won|won a|reward|cashback|refund|gift",
     "Don't pay a fee or share details to claim a prize or refund you did not expect."),
    (r"job|work from home|invest|profit|task|crypto",
     "Don't pay to get a job, and don't trust promises of quick or guaranteed profit."),
    (r"police|arrest|cbi|customs|parcel|courier",
     "Police do not arrest people over a video call. Don't pay. Hang up, tell your family and call 1930."),
    (r"whatsapp|instagram|facebook|friend asking",
     "If a friend asks for money online, call them on a number you already know. Never share login codes."),
    (r"wifi|wi fi", "Avoid banking on public Wi-Fi. Use your own mobile data instead."),
    (r"identify|spot|recognise|recognize|know if|real or fake|fake",
     "Warning signs: pressure to act quickly, requests for OTP or money, odd web addresses, short links "
     "and offers that sound too good. Check through the official app or website."),
    (r"report|complain|1930|helpline",
     "For cyber fraud in India call 1930, or report at cybercrime.gov.in."),
    (r"phishing", "Phishing is when someone pretends to be a trusted person or company to steal your "
     "details or money."),
    (r"hi|hello|hey", "Hello. Ask me about scams, OTPs, QR codes or what to do after clicking a link."),
    (r"thank|thanks", "You're welcome. Stay safe."),
    (r"link|website|safe|avoid|not do|dont",
     "Don't tap links in unexpected messages. Don't trust a message only because it shows a company's name. "
     "Don't act in a hurry."),
]

WORDS_KNOWN = ["example", "clicked", "password", "phishing", "lottery", "police", "blocked", "install",
               "hacked", "cashback", "refund", "report", "scammed", "invest", "money", "identify"]

def reply(question):
    words = re.sub(r"[^a-z0-9 ]", "", question.lower().replace("-", " ")).split()
    fixed = []
    for word in words:  # repair small spelling mistakes
        close = get_close_matches(word, WORDS_KNOWN, n=1, cutoff=0.8) if len(word) > 4 else []
        fixed.append(close[0] if close else word)
    text = " ".join(fixed)
    for pattern, answer in ANSWERS:
        if re.search(r"\b(?:" + pattern + r")(?:s|es|ed)?\b", text):
            return answer
    return ("I can only answer online safety questions from my saved list. The basic rules: don't share "
            "OTPs or passwords, don't pay or click in a hurry, and check with the company yourself. "
            "For fraud, call 1930.")

AI_MODEL = "gemini-3.5-flash-lite"
AI_RULES = ("You are the safety helper in TrustCheck, a student project about online scams in India. "
            "Answer online safety and fraud questions correctly, in plain short words, in under 90 words, "
            "in the language of the question. If unsure, say so. For money fraud give only the helpline 1930 "
            "and cybercrime.gov.in; never invent phone numbers or websites. Never ask for private details. "
            "Politely decline unrelated topics.")
URGENT = r"\b(lost|debited|deducted|otp|cvv|clicked|blackmail\w*|arrest)\b"

def ask_ai(question):
    """Returns (answer, problem). The key is read from Streamlit Secrets."""
    try:
        body = {"system_instruction": {"parts": [{"text": AI_RULES}]},
                "contents": [{"parts": [{"text": question[:500]}]}]}
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{AI_MODEL}:generateContent",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": st.secrets["GEMINI_API_KEY"]})
        with urllib.request.urlopen(request, timeout=30) as response:
            parts = json.load(response)["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip(), ""
    except Exception as error:
        return "", str(getattr(error, "code", type(error).__name__))

def answer(question, used):
    """Saved answers for urgent questions, the AI for the rest, saved answers if the AI fails."""
    if re.search(URGENT, question.lower()):
        return reply(question), "Saved safety answer"
    if used < 20:
        text, problem = ask_ai(question)
        if text:
            return text, "AI answer, may contain mistakes"
        return reply(question), f"Saved answer (AI unavailable: {problem})"
    return reply(question), "Saved answer (question limit reached)"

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
        card("#16a34a", "✅", "Looks safe", "This is an estimate, not a guarantee.")
    else:
        card("#dc2626", "🚨", "Not safe", "Do not open it, reply or share any details.")

def card(colour, icon, title, note):
    st.markdown(f'<div class="card" style="border-color:{colour}">'
                f'<h3 style="color:{colour}">{title}</h3><p>{note}</p></div>', unsafe_allow_html=True)

st.set_page_config(page_title="TrustCheck", page_icon=None)
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&display=swap');
.stApp {background:radial-gradient(ellipse at 80% 0%, #10264d 0%, #0a1222 45%, #070c17 100%); color:#e6edf7;}
header[data-testid="stHeader"] {background:transparent;}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button p
  {font-family:'IBM Plex Sans', sans-serif; color:#e6edf7;}
.brand {display:flex; align-items:center; gap:.6rem; font:700 1.1rem 'IBM Plex Sans',sans-serif;
        border-bottom:1px solid #1e2d4d; padding-bottom:.8rem;}
.hero {padding:1.6rem 0 .6rem;}
.hero h1 {font-size:2.5rem; line-height:1.15; margin:0; padding:0;}
.hero em {font-style:normal; color:#4ea1ff;}
.hero p {color:#93a4c3 !important;}
.tiles {display:grid; grid-template-columns:repeat(3,1fr); gap:.7rem; margin:.4rem 0 1.2rem;}
.tile {background:#0e1930; border:1px solid #1e2d4d; border-top:2px solid #4ea1ff; border-radius:8px;
       padding:.7rem .9rem; font-family:'IBM Plex Sans',sans-serif;}
.tile b {display:block; font-size:1.4rem;} .tile span {font-size:.8rem; color:#93a4c3;}
[role="tablist"] {flex-wrap:wrap; height:auto !important; overflow:visible !important; gap:.2rem;
                  background:#0e1930; border:1px solid #1e2d4d; border-radius:10px; padding:.3rem;}
[role="tab"] {flex:1; justify-content:center; border-radius:7px; padding:.45rem .7rem !important;
              height:auto !important; margin:0 !important;}
[role="tab"][aria-selected="true"] {background:#1d4ed8;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display:none;}
.stButton button {background:#1d4ed8; border:1px solid #3b82f6; border-radius:8px; padding:.5rem 1.6rem;}
.stButton button:hover {background:#2563eb; border-color:#93c5fd;}
textarea, input {background:#0e1930 !important; color:#e6edf7 !important;}
[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"],
[data-testid="stChatInput"] div {background:#0e1930 !important;}
.card {border:1px solid; border-left-width:6px; border-radius:8px; padding:.9rem 1.1rem; margin:1rem 0;
       background:#0e1930;}
.card h3 {margin:0; padding:0;} .card p {margin:.3rem 0 0;}
code, pre {white-space:pre-wrap !important; word-break:break-all !important;}
@media (max-width:640px) {
  .block-container {padding:3.5rem .9rem 2rem !important;}
  .hero h1 {font-size:1.8rem;}
  .tiles {gap:.4rem;} .tile {padding:.5rem;} .tile b {font-size:1.1rem;} .tile span {font-size:.68rem;}
  [role="tablist"] {display:grid !important; grid-template-columns:1fr 1fr 1fr;}
  [role="tab"] {min-height:42px;}
  .stButton, .stButton button {width:100% !important;}
  input, textarea {font-size:16px !important;}
}
.helpline {display:block; text-align:center; margin-top:2rem; padding:1.2rem; border-radius:12px;
           background:#3b0d14; border:2px solid #f87171; text-decoration:none !important;
           font-family:'IBM Plex Sans',sans-serif;}
.helpline span {display:block; color:#fecaca; font-size:1rem;}
.helpline b {display:block; color:#ffffff; font-size:2.6rem; line-height:1.2;}
[role="tab"]::after, [role="tablist"]::after, [role="tablist"]::before,
[data-testid="stTabs"] [role="presentation"] {display:none !important;}
[role="tab"], [role="tablist"], [data-testid="stTabs"] div {box-shadow:none !important;}
</style>""", unsafe_allow_html=True)
st.markdown(
    '<div class="brand"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#4ea1ff" '
    'stroke-width="2"><path d="M12 2l8 3v6c0 5-3.5 9-8 11-4.5-2-8-6-8-11V5z"/>'
    '<path d="M8.5 12l2.5 2.5 4.5-5"/></svg>TrustCheck</div>'
    '<div class="hero"><h1>Think it is a scam?<br><em>Check it first.</em></h1>'
    '<p>Links, QR codes and messages, checked before you act.</p></div>',
    unsafe_allow_html=True)

model = train_model()
history = st.session_state.setdefault("history", [])
scan, qr, msg, helptab, chat, about = st.tabs(["Scan link", "Scan QR", "Check message", "Help", "Chat", "Research"])

with scan:
    link = st.text_input("Link to check", key="link")
    if st.button("Scan link", type="primary") and link.strip():
        verdict, score = judge(link)
        guesses = [] if verdict != "Not safe" else lookalikes(link)
        if guesses:
            st.error("This looks like it may be copying a well-known site.")
            st.write("**Did you mean " + " or ".join(f"`{g}`" for g in guesses) + "?**")
            st.caption("Type the address yourself instead of tapping a link you were sent.")
        if verdict == "Not a link":
            st.info("Please paste only the link, without spaces.")
        else:
            result(verdict == "Looks safe")
            found = clues(clean_link(link))
            if verdict == "Not safe":
                for sign in warning_signs(found):
                    st.write("- " + sign)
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
    if st.button("Check message", type="primary") and body.strip():
        signs = email_signs(sender, body)
        result(not signs)
        for sign in signs:
            st.write("- " + sign)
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
    st.write("Ask me anything about staying safe online.")
    st.caption("Uses Google AI. Please leave out personal details.")
    talk = st.session_state.setdefault("talk", [])
    question = st.chat_input("Type your question")
    if question:
        used = sum(1 for t in talk if t[2].startswith("AI"))
        with st.spinner("Thinking..."):
            talk.append((question, *answer(question, used)))
    for asked, said, source in talk[-5:]:
        with st.chat_message("user"):
            st.write(asked)
        with st.chat_message("assistant"):
            st.write(said)
            st.caption(source)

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

st.markdown('<a class="helpline" href="tel:1930"><span>Lost money to a scam? Call now</span><b>1930</b>'
            '<span>or report at cybercrime.gov.in</span></a>', unsafe_allow_html=True)
