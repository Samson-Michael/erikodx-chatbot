# Erikodx Assist - Fixed, stable + self-learning hybrid
# Behavior: deterministic rule/classifier/retrieval primary -> RL only when uncertain
# Put this file in: C:/Users/HP/Desktop/chatbot_project_1 and run with `streamlit run <filename>.py`

import streamlit as st
import time, os, json, difflib, re
from pathlib import Path

# -------------------------
# Paths (adjust to your environment)
# -------------------------
BASE_DIR = r"C:/Users/HP/Desktop/chatbot_project_1"
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "erikodxit_faiss.index")
PASSAGES_PATH = os.path.join(BASE_DIR, "erikodxit_passages.pkl")
INTENT_CLF_PATH = os.path.join(BASE_DIR, "erikodxit_intent_clf.joblib")
RL_QPATH = os.path.join(BASE_DIR, "rl_qtable.npy")
RL_META = os.path.join(BASE_DIR, "rl_meta.json")

# -------------------------
# Minimal DB + constants (unchanged)
# -------------------------
COURSE_DB = {
    "Data Analysis with Excel and Power BI": {
        "price": 200000, "duration": "3 months",
        "description": "This course provides a comprehensive foundation in business data analysis using Microsoft Excel and Power BI.<br><br>"
                       "Learners will master Excel formulas, functions, pivot tables, data cleaning, and automation.<br><br>"
                       "The Power BI module covers data modeling, DAX, Power Query, and the creation of interactive dashboards "
                       "for reporting and strategic decision-making."
    },
    "Data Analysis with Python and SQL": {
        "price": 350000, "duration": "3 months",
        "description": "A practical, project-driven program that teaches end-to-end data analysis using Python and SQL.<br><br>"
                       "Students learn how to work with pandas, NumPy, and visualization libraries to clean, transform, and analyze datasets "
                       "for meaningful insights.<br><br>"
                       "The SQL component focuses on writing efficient queries, joins, aggregations, and managing relational databases for "
                       "analytics workflows.<br><br>"
                       "Ideal for roles requiring technical analysis, scripting, and data-driven problem solving."
    },
    "Data Engineering": {
        "price": 600000, "duration": "5 months",
        "description": "A specialized program designed to equip learners with the skills to design, build, and manage large-scale data "
                       "pipelines and infrastructure.<br><br>"
                       "The curriculum covers ETL/ELT processes, distributed systems, Apache Spark, workflow orchestration with Airflow, "
                       "and cloud data architectures.<br><br>"
                       "Students gain hands-on experience with real-world data engineering tools used in production environments."
    },
    "Machine Learning Engineering": {
        "price": 450000, "duration": "4 months",
        "description": "This course trains learners to build, train, and deploy machine learning models for real-world applications.<br><br>"
                       "Topics include supervised and unsupervised algorithms, model evaluation, feature engineering, and experiment tracking.<br><br>"
                       "The program also covers deployment strategies, APIs, containerization, and MLOps practices for scalable production-ready ML systems."
    },
    "Artificial Intelligence": {
        "price": 500000, "duration": "4 months",
        "description": "A hands-on introduction to core concepts in Artificial Intelligence including deep learning, computer vision, and "
                       "natural language processing.<br><br>"
                       "Students work with neural networks, transformers, and image-processing techniques using modern AI frameworks.<br><br>"
                       "The course includes practical projects and real-world use cases to build strong applied AI skills."
    },
    "Visualization and Dashboarding": {
        "price": 150000, "duration": "1 month",
        "description": "A focused program on designing clear, insightful, and interactive data visualizations.<br><br>"
                       "Students learn to build professional dashboards in Power BI and Tableau while applying visualization best practices.<br><br>"
                       "The course emphasizes storytelling, layout structure, report optimization, and business-focused presentation."
    }
}

CONTACT_INFO = {
    "address": "45 Molit Plaza, Okporo Road, Rumuogba, Port Harcourt, Rivers State",
    "email": "info@erikodxit.com",
    "phone": "+234 701 234 5678",
    "website": "www.erikodxit.com"
}

FIELD_KEYWORDS = {
    "machine learning": "Machine Learning Engineering",
    "ml": "Machine Learning Engineering",
    "data engineering": "Data Engineering",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "python and sql": "Data Analysis with Python and SQL",
    "excel and power bi": "Data Analysis with Excel and Power BI",
    "data analysis": "Data Analysis with Python and SQL",
    "visualization": "Visualization and Dashboarding"
}

POSITIVE_FEEDBACK = ["nice", "thanks", "great", "good", "perfect", "helpful"]
NEGATIVE_KEYWORDS = ["not happy", "bad", "wrong", "not helpful", "disappointed"]
DESCRIPTION_KEYWORDS = ["what is", "explain", "describe", "tell me about"]
PRICE_KEYWORDS = ["price", "cost", "fee", "how much"]
DURATION_KEYWORDS = ["duration", "how long", "length"]
SCHEDULE_KEYWORDS = ["batch", "batches", "weekday", "weekend"]

# -------------------------
# UI styles (kept)
# -------------------------
st.set_page_config(page_title="Erikodx Assist", layout="centered")
st.markdown("""
<style>
body { background-color: #0d0f14; }
.block-container { padding-top: 28px; max-width: 900px; }
.header-title { font-size: 32px; font-weight: 800; color: white; }
.header-status { color: #8f94a0; margin-bottom: 18px; }
.chat-bubble { padding: 14px 18px; border-radius: 14px; margin: 8px 0; max-width: 70%; font-size: 15px; line-height: 1.4; }
.bot-bubble { background: #1b1f27; color: #e5e5e5; margin-right: auto; border: 1px solid #2b2f38; }
.user-bubble { background: #232832; color: #e5e5e5; margin-left: auto; border: 1px solid #2d323c; }
.stChatInput textarea { background: #1a1d22 !important; color: white !important; border-radius: 22px !important; border: 1px solid #2d323c !important; padding: 14px 18px !important; }
.stChatInput button { background: #4d79f6 !important; border-radius: 50% !important; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header-title">Erikodx Assist</div><div class="header-status">Online ●</div>', unsafe_allow_html=True)

# -------------------------
# Model loading (robust)
# -------------------------
@st.cache_resource
def load_models():
    resources = {}
    try:
        from sentence_transformers import SentenceTransformer
        resources['embedder'] = SentenceTransformer("all-MiniLM-L6-v2")
    except:
        resources['embedder'] = None
    try:
        import faiss
        resources['faiss'] = faiss
    except:
        resources['faiss'] = None
    try:
        import joblib
        if os.path.exists(INTENT_CLF_PATH):
            resources['clf'] = joblib.load(INTENT_CLF_PATH)
        else:
            resources['clf'] = None
    except:
        resources['clf'] = None
    try:
        import pickle
        if os.path.exists(PASSAGES_PATH):
            with open(PASSAGES_PATH, "rb") as f:
                resources['passages'] = pickle.load(f)
        else:
            resources['passages'] = []
    except:
        resources['passages'] = []
    try:
        if resources.get('faiss') is not None and os.path.exists(FAISS_INDEX_PATH):
            resources['index'] = resources['faiss'].read_index(FAISS_INDEX_PATH)
        else:
            resources['index'] = None
    except:
        resources['index'] = None
    return resources

models = load_models()
embedder = models.get('embedder')
faiss_lib = models.get('faiss')
index = models.get('index')
passages = models.get('passages', [])
clf = models.get('clf')

# (Removed Model Status Sidebar Section)

# -------------------------
# RL Agent
# -------------------------
rl_agent = None
try:
    from rl_agent import RLAgent
    rl_agent = RLAgent(n_states=32, n_actions=5, qtable_path=RL_QPATH, meta_path=RL_META, epsilon=0.12)
except:
    rl_agent = None

# -------------------------
# Helpers
# -------------------------
def normalize_text(s):
    if not s: return ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s)

def tokens(s): return normalize_text(s).split()

def fuzzy_match_course(query):
    q = normalize_text(query)
    for phrase, course in FIELD_KEYWORDS.items():
        if phrase in q:
            return course
    for course in COURSE_DB:
        if normalize_text(course) in q:
            return course
    q_tokens = set(tokens(q))
    for course in COURSE_DB:
        if q_tokens & set(tokens(course)):
            return course
    import difflib
    candidates = difflib.get_close_matches(q, list(COURSE_DB.keys()), n=1, cutoff=0.75)
    return candidates[0] if candidates else None

SMALL_TALK = ["hi","hello","hey","good morning","good afternoon","good evening","how are you"]

def detect_intent_rule(query):
    q = normalize_text(query)
    if any(q.startswith(k) or f" {k} " in f" {q} " for k in SMALL_TALK): return "greeting"
    if any(k in q for k in ["what is erikodxit", "who is erikodxit", "about erikodxit"]): return "company_info"
    if any(k in q for k in ["address","contact","email","phone"]): return "contact_info"
    if any(k in q for k in ["all courses","list courses"]): return "all_courses"
    if any(k in q for k in PRICE_KEYWORDS): return "ask_price"
    if any(k in q for k in DURATION_KEYWORDS): return "ask_duration"
    if any(k in q for k in SCHEDULE_KEYWORDS): return "batch_info"
    if any(k in q for k in NEGATIVE_KEYWORDS): return "negative_feedback"
    if any(q.startswith(k) or k in q for k in DESCRIPTION_KEYWORDS): return "course_description"

    if clf is not None and embedder is not None:
        try:
            emb = embedder.encode([query], convert_to_numpy=True)
            if hasattr(clf,"predict_proba"):
                probs = clf.predict_proba(emb)
                pred_idx = probs.argmax(axis=1)[0]
                return clf.classes_[pred_idx], float(probs.max())
            else:
                return clf.predict(emb)[0], 0.6
        except:
            pass
    return None

def retrieve(query, k=2):
    if index is None or embedder is None: return []
    try:
        q_emb = embedder.encode([query], convert_to_numpy=True)
        faiss_lib.normalize_L2(q_emb)
        D,I = index.search(q_emb,k)
        return [passages[i] for i in I[0] if i < len(passages)]
    except:
        return []

RULE_TO_STATE = {
    "greeting":0,"company_info":1,"contact_info":2,"all_courses":3,"batch_info":4,
    "ask_price":5,"ask_duration":6,"course_description":7,"positive_feedback":8,
    "neutral":9,"negative_feedback":10,"unknown":11,"describe":12,"other":13
}

def rule_state_idx(rule_val, last_course_flag=False):
    if isinstance(rule_val, tuple): rule_str = rule_val[0]
    else: rule_str = rule_val or "unknown"
    base = RULE_TO_STATE.get(rule_str, RULE_TO_STATE["unknown"])
    if last_course_flag: base = (base + 1) % (rl_agent.n_states if rl_agent else 32)
    return base

def apply_action_policy(action, rule, base_reply, query, last_course):
    if action == 0: return base_reply
    if action == 1:
        if last_course: return f"Do you want more details on {last_course}, or would you like its price and schedule?"
        guess = fuzzy_match_course(query)
        return f"Do you mean {guess}? Would you like the outline or fees?" if guess else "Could you clarify? Do you want course details, pricing or schedule?"
    if action == 2:
        return "I can register you now. Please provide your full name, email and preferred batch."
    if action == 3:
        if last_course:
            d = COURSE_DB[last_course]
            return f"{d['description']}<br><br><b>Duration:</b>{d['duration']}<br><br><b>Fee:</b>₦{d['price']:,}"
        return base_reply + "<br><br>Would you like a syllabus outline?"
    if action == 4:
        return "Let me escalate this to support…"
    return base_reply

# -------------------------
# Session state
# -------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [{"role":"assistant","content":"Hello! I'm ErikoBot, how can I help you today?"}]
if "last_course" not in st.session_state: st.session_state.last_course = None
if "prev_state_idx" not in st.session_state: st.session_state.prev_state_idx = None
if "prev_action" not in st.session_state: st.session_state.prev_action = None
if "awaiting_response" not in st.session_state: st.session_state.awaiting_response = False

# -------------------------
# Sidebar Controls (unchanged)
# -------------------------
with st.sidebar:
    st.title("Controls")
    if st.button("Save RL"):
        if rl_agent:
            try: rl_agent.save(); st.success("Saved.")
            except Exception as e: st.error(e)
    if st.button("Clear chat"):
        st.session_state.messages = [{"role":"assistant","content":"Hello! I'm ErikoBot, how can I help you today?"}]
        st.session_state.last_course = None
        st.rerun()

    st.markdown("---")
    st.write("Feedback:")
    if st.button("👍 Helpful"):
        if rl_agent and st.session_state.prev_state_idx is not None:
            rl_agent.update(st.session_state.prev_state_idx, st.session_state.prev_action, 1.0, st.session_state.prev_state_idx)
            rl_agent.save()
            st.success("Thanks!")
    if st.button("👎 Not helpful"):
        if rl_agent and st.session_state.prev_state_idx is not None:
            rl_agent.update(st.session_state.prev_state_idx, st.session_state.prev_action, -1.0, st.session_state.prev_state_idx)
            rl_agent.save()
            st.success("Recorded.")

# -------------------------
# Chat Display
# -------------------------
messages_placeholder = st.container().empty()

def render_messages_html(messages, include_streaming=None):
    html=[]
    for m in messages:
        bubble = "bot-bubble" if m["role"]=="assistant" else "user-bubble"
        html.append(f"<div class='chat-bubble {bubble}'>{m['content']}</div>")
    if include_streaming:
        html.append(f"<div class='chat-bubble bot-bubble'>{include_streaming}</div>")
    return "\n".join(html)

messages_placeholder.markdown(render_messages_html(st.session_state.messages), unsafe_allow_html=True)

# -------------------------
# Chat Input
# -------------------------
prompt = st.chat_input("Type your message...")

if prompt:
    if st.session_state.awaiting_response:
        st.warning("Still generating…")
    else:
        st.session_state.awaiting_response = True
        st.session_state.messages.append({"role":"user","content":prompt})

        qnorm = normalize_text(prompt)
        course_guess = fuzzy_match_course(qnorm)
        if course_guess: st.session_state.last_course = course_guess

        detection = detect_intent_rule(qnorm)
        rule=None; classifier_conf=0
        if isinstance(detection,tuple):
            rule, classifier_conf = detection[0], detection[1]
        else:
            rule=detection

        base_reply=None

        if rule=="greeting": base_reply="Hello! I'm ErikoBot — how can I help you today?"
        elif rule=="company_info": base_reply="Erikodxit is a modern tech training institute..."
        elif rule=="contact_info":
            base_reply=f"📍{CONTACT_INFO['address']}<br>📧{CONTACT_INFO['email']}<br>📞{CONTACT_INFO['phone']}"
        elif rule=="all_courses":
            base_reply="<br>".join([f"- {c}: ₦{COURSE_DB[c]['price']:,} ({COURSE_DB[c]['duration']})" for c in COURSE_DB])
        elif rule=="batch_info":
            base_reply="We offer Weekday and Weekend batches..."
        elif rule=="ask_price":
            if st.session_state.last_course:
                d = COURSE_DB[st.session_state.last_course]
                base_reply=f"<b>Course:</b>{st.session_state.last_course}<br><b>Price:</b>₦{d['price']:,}<br><b>Duration:</b>{d['duration']}"
            else:
                base_reply="Please tell me the course name."
        elif rule=="ask_duration":
            if st.session_state.last_course:
                d = COURSE_DB[st.session_state.last_course]
                base_reply=f"<b>Course:</b>{st.session_state.last_course}<br><b>Duration:</b>{d['duration']}<br><b>Fee:</b>₦{d['price']:,}"
            else:
                base_reply="Which course duration do you want?"
        elif rule in ("course_description","describe"):
            if st.session_state.last_course:
                d = COURSE_DB[st.session_state.last_course]
                base_reply=f"{d['description']}<br><b>Duration:</b>{d['duration']}<br><b>Fee:</b>₦{d['price']:,}"
            else:
                base_reply="Please specify the course you want details about."
        else:
            hits = retrieve(prompt)
            if hits: base_reply = hits[0]
            else: base_reply = None

        CONFIDENCE_THRESHOLD = 0.62
        deterministic = rule in ("greeting","company_info","contact_info","all_courses","batch_info","ask_price","ask_duration","course_description")
        clf_confident = classifier_conf >= CONFIDENCE_THRESHOLD

        last_flag = bool(st.session_state.last_course)
        state_idx = rule_state_idx(rule,last_flag)

        chosen_action=0
        if rl_agent and not deterministic and not clf_confident:
            try: chosen_action = int(rl_agent.choose_action(state_idx))
            except: chosen_action=0

        if base_reply is None:
            base_reply="I’m not sure about that. Could you rephrase?"

        final_reply = apply_action_policy(chosen_action, rule if not isinstance(rule,tuple) else rule[0], base_reply, prompt, st.session_state.last_course)

        st.session_state.prev_state_idx = state_idx
        st.session_state.prev_action = chosen_action

        messages_placeholder.markdown(render_messages_html(st.session_state.messages, include_streaming=""), unsafe_allow_html=True)

        def reply_stream(text):
            words=text.split()
            cur=""
            for w in words:
                cur+=w+" "
                yield cur
                time.sleep(0.04)

        for part in reply_stream(final_reply):
            messages_placeholder.markdown(render_messages_html(st.session_state.messages, include_streaming=part), unsafe_allow_html=True)

        st.session_state.messages.append({"role":"assistant","content":final_reply})
        messages_placeholder.markdown(render_messages_html(st.session_state.messages), unsafe_allow_html=True)

        if rl_agent:
            try:
                if rl_agent.meta.get("visits",0) % 50 == 0:
                    rl_agent.save()
            except:
                pass

        st.session_state.awaiting_response = False
