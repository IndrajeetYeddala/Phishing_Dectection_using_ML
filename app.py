import streamlit as st
import joblib
import re
from serpapi import GoogleSearch
from defs import get_lemmas
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from urllib.parse import urlparse
import datetime

# Load models
dt_model = joblib.load("decision_tree_model.pkl")
nb_model = joblib.load("bayes_spam_model.pkl")

# Load vectorizer and transformer for Naive Bayes
bow = joblib.load("vectorizer.pkl")
tfidf = joblib.load("tfidf.pkl")

# SerpAPI key and client setup
SERPAPI_KEY = "drop ur api key here"

def get_alternative_sites(query, num_results=3):
    try:
        params = {
            "engine": "google",
            "q": query,
            "api_key": SERPAPI_KEY,
            "num": num_results
        }
        search = GoogleSearch(params)
        results = search.get_dict()

        alternatives = []
        for res in results.get("organic_results", []):
            title = res.get("title")
            link = res.get("link")
            snippet = res.get("snippet", "")
            if title and link:
                alternatives.append({"title": title, "link": link, "snippet": snippet})
            if len(alternatives) >= num_results:
                break
        return alternatives
    except Exception as e:
        st.error(f"Error fetching alternatives: {e}")
        return []

st.title("🛡️ Phishing & Spam Detection")
st.write("Check if a website, email, or message is safe. Always be cautious!")

user_input = st.text_area("Paste a website URL, SMS, or email text below:")

def is_url(text):
    return bool(re.search(r"(https?://|www\.)[^\s]+", text)) or bool(re.search(r"\.\w{2,}", text))

def extract_features(url):
    features = []
    features.append(len(url))
    features.append(url.count('.'))
    features.append(1 if '@' in url else 0)
    domain = urlparse(url).netloc
    features.append(1 if '-' in domain else 0)
    features.append(len(re.findall(r'\d', url)))
    features.append(len(re.findall(r'[a-zA-Z]', url)))
    features.append(1 if url.startswith("https") else 0)
    suspicious_words = ['secure', 'account', 'webscr', 'login', 'ebayisapi', 'signin', 'banking', 'confirm']
    features.append(sum([1 for word in suspicious_words if word in url.lower()]))
    features.append(url.count('?') + url.count('&'))
    path = urlparse(url).path
    features.append(path.count('/'))
    ip_pattern = re.compile(r'(\d{1,3}\.){3}\d{1,3}')
    features.append(1 if ip_pattern.search(domain) else 0)
    features.append(len(domain))
    features.append(domain.count('.') - 1 if domain.count('.') > 1 else 0)
    features.append(1 if ':' in domain.split(':')[-1] else 0)
    features.append(1 if 'www' in domain else 0)
    features.append(len(re.findall(r'[A-Z]', url)))
    features.append(path.count('-'))
    features.append(url.count('_'))
    features.append(url.count('='))
    features.append(url.count('#'))
    features.append(url.count('%20'))
    features.append(url.count('%') - url.count('%20'))
    features.append(url.count(','))
    features.append(url.count(';'))
    features.append(len(path))
    features.append(len(re.findall(r'\d', domain)))
    features.append(len(re.findall(r'[a-zA-Z]', domain)))
    features.append(1 if 'login' in url.lower() else 0)
    features.append(1 if ip_pattern.search(path) else 0)
    features.append(1 if 'admin' in url.lower() else 0)
    return features

def check_url(url):
    features = [extract_features(url)]
    return dt_model.predict(features)[0]

# New helper function to detect spam keywords
def contains_spam_keywords(text):
    spam_keywords = [
        "free", "urgent", "winner", "prize", "click", "claim", "offer",
        "loan", "win", "gift", "cash", "congratulations", "guaranteed", "buy now"
    ]
    text_lower = text.lower()
    return any(word in text_lower for word in spam_keywords)

def check_text(text):
    # First check for spam keywords (quick heuristic)
    if contains_spam_keywords(text):
        return "spam"
    # Otherwise use the model prediction
    transformed = bow.transform([text])
    tfidf_input = tfidf.transform(transformed)
    return nb_model.predict(tfidf_input)[0]

result = None

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter something first.")
    else:
        if is_url(user_input) and len(user_input.strip().split()) == 1:
            result = check_url(user_input)

            domain = urlparse(user_input).netloc or user_input
            search_query = f"official website similar to {domain}"
            alternatives = get_alternative_sites(search_query)

            if result == -1:
                st.success("🟢 This website appears to be safe.")

                st.markdown("### 🔒 Secure Connection (HTTPS)")
                st.markdown("<p style='color:green;'>This website uses HTTPS ensuring data is encrypted.</p>", unsafe_allow_html=True)

                st.markdown("### 📄 Basic Information")
                st.write("Likely a legitimate and trusted website.")

                st.markdown("### 🛡️ Key Safety Guidelines")
                st.markdown("""
                - ✅ Verify the HTTPS and domain name carefully.<br>
                - ✅ Look for official contact information or business pages.<br>
                - ❌ Avoid entering sensitive information on unexpected pop-ups or forms.
                """, unsafe_allow_html=True)

                st.markdown("### 🔗 Similar Trusted Alternatives")
                if alternatives:
                    for alt in alternatives:
                        st.markdown(f"- [{alt['title']}]({alt['link']})")
                        if alt['snippet']:
                            st.caption(alt['snippet'])
                else:
                    st.markdown("- [example.com](https://example.com)")

            else:
                st.error("🔴 Warning: This website appears to be unsafe or phishing.")

                st.markdown("### ⚠️ Phishing Risk Detected")
                st.markdown("<p style='color:red;'>Potential phishing behavior detected. Please proceed with caution.</p>", unsafe_allow_html=True)

                st.markdown("### 🔗 Safer Alternatives")
                if alternatives:
                    for alt in alternatives:
                        st.markdown(f"- [{alt['title']}]({alt['link']})")
                        if alt['snippet']:
                            st.caption(alt['snippet'])
                else:
                    st.markdown("- trusted.com")

                st.markdown("### 🚫 Important Do's and Don'ts")
                st.markdown("""
                - ✅ Only enter sensitive data on verified secure websites.<br>
                - ❌ Do not click suspicious links or download unknown files.<br>
                - ❌ Avoid entering passwords or banking details on untrusted sites.
                """, unsafe_allow_html=True)

        else:
            result = check_text(user_input)
            if str(result).lower() in ["ham", "not spam", "0"]:
                st.success("🟢 This message or email does not appear to be spam.")

                st.markdown("### 📥 Message Status")
                st.markdown("<p style='color:green;'>Looks safe, but always stay cautious.</p>", unsafe_allow_html=True)

                st.markdown("### 🛡️ Tips to Stay Safe")
                st.markdown("""
                - ✅ Ignore unknown or unsolicited messages.<br>
                - ✅ Do not share personal data via email or text.<br>
                """, unsafe_allow_html=True)
            else:
                st.error("🔴 This message appears to be spam or scam.")

                st.markdown("### 🚫 Suspicious Message Detected")
                st.markdown("<p style='color:red;'>Suspicious patterns detected, please be cautious.</p>", unsafe_allow_html=True)

                st.markdown("### ⚠️ Safety Measures")
                st.markdown("""
                - ❌ Do not click suspicious links.<br>
                - ❌ Avoid downloading attachments from unknown sources.<br>
                - ✅ Report the message if unsure.<br>
                """, unsafe_allow_html=True)

# Report feature with user comment input and saving report to file

if 'show_report_form' not in st.session_state:
    st.session_state.show_report_form = False

if st.button("Report"):
    st.session_state.show_report_form = True

if st.session_state.show_report_form:
    st.markdown("### 📝 Report an issue with this detection")
    report_comment = st.text_area("Please describe the issue or why you think this result is incorrect:")

    if st.button("Submit Report"):
        try:
            with open("reports.txt", "a") as f:
                f.write(f"Time: {datetime.datetime.now()}\n")
                f.write(f"User input: {user_input}\n")
                f.write(f"Model result: {result}\n")
                f.write(f"User comment: {report_comment}\n")
                f.write("-" * 50 + "\n")
            st.success("Thank you! Your report has been submitted.")
            st.session_state.show_report_form = False
        except Exception as e:
            st.error(f"Error saving report: {e}")

