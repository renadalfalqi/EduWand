# app.py — EduWand Adaptive MCQ (RAG + student gamification + Teacher Dashboard)

from __future__ import annotations

import os
import glob
import uuid
import json
import random
from typing import Dict, List, Any, Optional

import streamlit as st

# our db + teacher dashboard
from db import init_db, save_answer
from teacher_dashboard import teacher_view

# ===============================
# --------- PAGE / THEME --------
# ===============================
st.set_page_config(page_title="EduWand — Adaptive MCQ", page_icon="📕", layout="centered")

THEME_CSS = """
<style>
.block-container { max-width: 900px; }
.app-title h1 { font-weight: 800; letter-spacing: -0.3px; margin-bottom: 0.2rem; }
.caption { color: #6b7280; font-size: 0.95rem; margin-bottom: 0.75rem; }
.meta-line { font-size: 0.9rem; color: #6b7280; margin-bottom: 0.5rem; }
.question-card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 1rem; background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.wand { display:inline-block; animation: sparkle 1.2s ease-in-out infinite; }
@keyframes sparkle {
  0%, 100% { filter: drop-shadow(0 0 0px rgba(255,215,0,0.0)); transform: translateY(0); }
  50%      { filter: drop-shadow(0 0 6px rgba(255,215,0,0.9)); transform: translateY(-1px); }
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

st.markdown("<div class='app-title'><h1>📕 EduWand — Adaptive MCQ <span class='wand'>🪄</span></h1></div>", unsafe_allow_html=True)
st.markdown("""
<div class='caption'>
Spark understanding… and wave your wand of mastery — let’s play math! 🪄
</div>
""", unsafe_allow_html=True)

# init DB + session
init_db()
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

# ===============================
# --------- RAG IMPORT ----------
# ===============================
_RAG_IMPORT_ERROR = None
try:
    import rag_core  # your file
    _RAG_AVAILABLE = True
except Exception as e:
    _RAG_AVAILABLE = False
    _RAG_IMPORT_ERROR = repr(e)

# ===============================
# ------- CACHE / PATHS ---------
# ===============================
CACHE_DIR = os.environ.get("EDUWAND_CACHE_DIR", ".eduwand_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
MERGED_INDEX_DATA = os.path.join(CACHE_DIR, "merged_for_index.json")
INDEX_DIR_DEFAULT = os.environ.get("EDUWAND_INDEX_DIR", CACHE_DIR)
TOP_K_RETRIEVED = int(os.environ.get("EDUWAND_TOPK", "12"))

# ===============================
# ------- DATA SOURCES ----------
# ===============================
DATASET_SOURCES: List[str] = [
    "/content/drive/MyDrive/eduwand/data/*.json",
    "data/*.json",
    "/mnt/data/*.json",
]


def _maybe_override_sources(sources: List[str]) -> List[str]:
    env_ds = os.environ.get("EDUWAND_DATASET")
    if env_ds:
        parts = [s.strip() for s in env_ds.split(",") if s.strip()]
        return parts if parts else sources
    try:
        sec = st.secrets.get("dataset_path", None)
    except Exception:
        sec = None
    if sec:
        parts = [s.strip() for s in str(sec).split(",") if s.strip()]
        return parts if parts else sources
    return sources


def _iter_source_files(src_items: List[str]) -> List[str]:
    paths: List[str] = []
    for item in src_items:
        if not item:
            continue
        if any(ch in item for ch in "*?[]"):
            paths.extend(glob.glob(item))
        elif os.path.isdir(item):
            paths.extend(glob.glob(os.path.join(item, "*.json")))
        elif os.path.isfile(item):
            paths.append(item)
    seen = set(); out = []
    for p in paths:
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def _load_json_file(path: str) -> List[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        elif isinstance(data, dict):
            if "questions" in data and isinstance(data["questions"], list):
                return [d for d in data["questions"] if isinstance(d, dict)]
            else:
                return [data]
    except Exception:
        return []
    return []


# ===============================
# --------- NORMALIZATION -------
# ===============================
def normalize_level(value) -> str:
    try:
        s = str(value).strip().lower()
    except Exception:
        return "easy"
    aliases = {
        "e": "easy", "ez": "easy", "beginner": "easy", "intro": "easy", "basic": "easy",
        "m": "medium", "med": "medium", "moderate": "medium", "normal": "medium",
        "h": "hard", "hd": "hard", "difficult": "hard", "challenging": "hard",
    }
    s = aliases.get(s, s)
    if s in {"easy", "medium", "hard"}:
        return s
    if s.startswith("ea"): return "easy"
    if s.startswith("me") or s.startswith("md"): return "medium"
    if s.startswith("ha") or s.startswith("hr") or s.startswith("hd") or s.startswith("di"): return "hard"
    return "easy"


@st.cache_data(show_spinner=False)
def _merge_all_items(sources: List[str]) -> List[dict]:
    files = _iter_source_files(sources)
    items: List[dict] = []
    for fp in files:
        items.extend(_load_json_file(fp))
    return items


@st.cache_data(show_spinner=False)
def _build_structure(items: List[dict]) -> Dict[int, Dict[str, List[dict]]]:
    acc: Dict[int, Dict[str, List[dict]]] = {}
    for q in items:
        if not isinstance(q, dict):
            continue
        grade = q.get("grade"); topic = q.get("topic")
        if grade is None or topic is None:
            continue
        acc.setdefault(int(grade), {}).setdefault(str(topic), []).append(q)
    order = {"easy": 0, "medium": 1, "hard": 2}
    for g in list(acc.keys()):
        for t in list(acc[g].keys()):
            acc[g][t].sort(key=lambda x: order.get(normalize_level(x.get("level", "")), 99))
    return acc


def _write_merged_file_for_index(items: List[dict], out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"questions": items}, f, ensure_ascii=False)
    return out_path


# ===============================
# --------- RAG HELPERS ---------
# ===============================
@st.cache_resource(show_spinner=False)
def _maybe_build_index(merged_json_path: str, index_dir: str):
    if not _RAG_AVAILABLE:
        return None
    try:
        return rag_core.build_or_load_index(merged_json_path, index_dir)
    except Exception as e:
        st.session_state["rag_error"] = repr(e)
        return None


def _rank_qids_by_retrieval(db, grade: int, topic: str, k: int = 50) -> Dict[str, int]:
    if db is None:
        return {}
    query = f"{topic} grade {grade} multiple-choice math question"
    try:
        try:
            docs_scores = db.similarity_search_with_score(query, k=k)
            docs = [d for d, _ in docs_scores]
        except Exception:
            docs = db.similarity_search(query, k=k)
    except Exception:
        return {}
    rank = {}
    for i, d in enumerate(docs):
        md = getattr(d, "metadata", {}) or {}
        qid = md.get("question_id")
        if qid and qid not in rank:
            rank[qid] = i
    return rank


# ===============================
# --------- FLOW STATE ----------
# ===============================
class FlowState:
    def __init__(self):
        ss = st.session_state
        ss.setdefault("sid", str(uuid.uuid4()))
        ss.setdefault("structure", {})
        ss.setdefault("grade", None)
        ss.setdefault("topic", None)
        ss.setdefault("seq", [])
        ss.setdefault("q_idx", 0)
        ss.setdefault("mode", "main")
        ss.setdefault("fu_idx", 0)
        ss.setdefault("history", [])
        ss.setdefault("await_next", False)
        ss.setdefault("feedback", {})
        ss.setdefault("nav_next", None)
        ss.setdefault("mastered", False)
        ss.setdefault("retry_count", 0)
        ss.setdefault("db", None)
        ss.setdefault("topic_mistakes", {})
        ss.setdefault("last_owl_msg", "")  # ← عشان ما تختفي الرسالة

    @property
    def structure(self): return st.session_state.structure
    @property
    def grade(self): return st.session_state.grade
    @property
    def topic(self): return st.session_state.topic
    @property
    def seq(self): return st.session_state.seq
    @property
    def q_idx(self): return st.session_state.q_idx
    @property
    def mode(self): return st.session_state.mode
    @property
    def fu_idx(self): return st.session_state.fu_idx


def current_question(state: FlowState) -> Optional[dict]:
    if 0 <= state.q_idx < len(state.seq):
        base = state.seq[state.q_idx]
        if state.mode == "main":
            return base
        fus = base.get("follow_up_questions", []) or []
        if 0 <= st.session_state.fu_idx < len(fus):
            return fus[st.session_state.fu_idx]
    return None


def check_answer(q: dict, selected: str) -> tuple[bool, str]:
    correct = str(q.get("answer", "")).strip()
    chosen = str(selected or "").strip()
    return (chosen == correct), correct


# ===============================
# --- AI feedback helpers (NEW) -
# ===============================
def ensure_gen_feedback(current_item: dict, student_choice: str):
    if not current_item or not student_choice:
        return None
    if not _RAG_AVAILABLE:
        return None
    gid = current_item.get("question_id", f"qidx-{st.session_state.get('q_idx', 0)}")
    key = f"gen::{st.session_state.get('mode','main')}::{gid}::{student_choice}"
    st.session_state.setdefault("gen_feedback_cache", {})
    if key not in st.session_state.gen_feedback_cache:
        try:
            db = st.session_state.get("db")
            gen = rag_core.generate_feedback_for_item(current_item, student_choice=student_choice, db=db)
            if hasattr(gen, "model_dump"):
                st.session_state.gen_feedback_cache[key] = gen.model_dump()
            elif hasattr(gen, "dict"):
                st.session_state.gen_feedback_cache[key] = gen.dict()
            else:
                st.session_state.gen_feedback_cache[key] = gen
        except Exception as e:
            st.session_state.gen_feedback_cache[key] = {
                "hint": "",
                "worked_solution": "",
                "option_rationales": {},
                "_error": str(e),
            }
    return st.session_state.gen_feedback_cache.get(key)


def show_ai_feedback_block(qid: str):
    fb = st.session_state.get("feedback") or {}
    if fb.get("qid") != qid or not st.session_state.get("await_next"):
        return

    # latest student choice for this qid
    student_choice = None
    for rec in reversed(st.session_state.get("history") or []):
        try:
            _qid, _is_correct, _is_fu, _selected, _correct = rec
            if _qid == qid:
                student_choice = _selected
                break
        except Exception:
            continue
    if not student_choice:
        return

    # find item
    item = None
    seq = st.session_state.get("seq") or []
    for base in seq:
        if base.get("question_id") == qid:
            item = base; break
        for fu in (base.get("follow_up_questions") or []):
            if fu.get("question_id") == qid:
                item = fu; break
        if item: break

    gen = ensure_gen_feedback(item, student_choice)
    if not gen:
        return

    if gen.get("hint"):
        st.markdown("**AI Hint**")
        st.write(gen.get("hint"))

    if gen.get("worked_solution"):
        with st.expander("Show worked solution"):
            st.write(gen.get("worked_solution"))

    rats = gen.get("option_rationales") or {}
    if rats:
        with st.expander("Why each option?"):
            for L in ["A", "B", "C", "D"]:
                if rats.get(L):
                    st.markdown(f"**{L}.** {rats[L]}")


def show_feedback_block(qid: str):
    fb = st.session_state.get("feedback") or {}
    if fb.get("qid") != qid or not st.session_state.get("await_next"):
        return
    if fb.get("is_correct"):
        st.success("✅ Correct! Great job.")
    else:
        st.info(f"❗ Not quite. The correct answer is **{fb.get('correct_letter','')}**.")


# ===============================
# ------------- APP -------------
# ===============================
def _dedup_by_qid(items: List[dict]) -> List[dict]:
    seen, out = set(), []
    for q in items:
        qid = q.get("question_id")
        if not qid or qid not in seen:
            out.append(q)
            if qid:
                seen.add(qid)
    return out


def _ci_pick(value, options):
    if value is None:
        return None
    v = str(value).strip().lower()
    for opt in options or []:
        if str(opt).strip().lower() == v:
            return opt
    return None


def main():
    # load items
    sources = _maybe_override_sources(DATASET_SOURCES)
    items = _merge_all_items(sources)
    if not items:
        st.error("No dataset items found. Check DATASET_SOURCES or provide valid JSON files.")
        return

    structure = _build_structure(items)
    st.session_state.structure = structure

    # init flow
    _ = FlowState()

    # build/load index
    merged_json = _write_merged_file_for_index(items, MERGED_INDEX_DATA)
    db = _maybe_build_index(merged_json, INDEX_DIR_DEFAULT)
    st.session_state.db = db

    # ===== sidebar (mode etc.) =====
    with st.sidebar:
        st.markdown("""
        <div style="background:#eef2ff;border:1px solid #e0e7ff;border-radius:12px;padding:10px 12px;margin-bottom:10px;">
          <strong>EduWand mode:</strong><br/>
          Adaptive MCQ with RAG.
        </div>
        """, unsafe_allow_html=True)
        mode = st.radio("Select mode", ["Student", "Teacher"])
        lang = st.selectbox("UI language (beta)", ["English", "Arabic"])

    if mode == "Teacher":
        with st.sidebar:
            pwd = st.text_input("Teacher password", type="password")
        if pwd == "eduwand123":
            teacher_view()
        else:
            st.warning("Enter teacher password.")
        return

    # student sidebar data/index
    with st.sidebar:
        st.header("📚 Data & Index")
        files_matched = _iter_source_files(sources)
        st.caption(f"Files matched: {len(files_matched)}")
        st.caption(f"Index dir: {INDEX_DIR_DEFAULT}")
        err = st.session_state.get("rag_error") or _RAG_IMPORT_ERROR
        if _RAG_AVAILABLE and db is not None:
            st.success("RAG index: ready")
        else:
            st.error("RAG index: disabled or unavailable")
            if err:
                st.code(err, language="text")
        if st.button("Reset session", width="stretch"):
            for k in [
                "grade","topic","seq","q_idx","mode","fu_idx","history","await_next",
                "feedback","nav_next","mastered","retry_count","_flow_sig",
                "gen_feedback_cache","topic_select","welcomed","points","topic_mistakes","last_owl_msg"
            ]:
                if k in st.session_state: del st.session_state[k]
            st.rerun()

    # ===== grade/topic selection =====
    grades = sorted(structure.keys())
    if not grades:
        st.warning("No grades found in dataset.")
        return

    if st.session_state.get("grade") not in grades:
        st.session_state.grade = grades[0]

    c1, c2 = st.columns(2)
    with c1:
        sel_grade = st.selectbox(
            "Grade",
            grades,
            index=grades.index(st.session_state.grade),
            key="grade_select"
        )

    grade_changed = (sel_grade != st.session_state.grade)
    st.session_state.grade = sel_grade

    topics = sorted(structure[st.session_state.grade].keys())
    if not topics:
        st.warning("No topics for this grade.")
        return

    if grade_changed:
        st.session_state.pop("topic_select", None)
        st.session_state.topic = topics[0]
    else:
        st.session_state.topic = _ci_pick(st.session_state.get("topic"), topics) or topics[0]

    current_topic = st.session_state.topic
    topic_index = topics.index(current_topic) if current_topic in topics else 0

    with c2:
        chosen_topic = st.selectbox(
            "Topic",
            topics,
            index=topic_index,
            key="topic_select"
        )

    st.session_state.topic = chosen_topic

    # ===== build/refill seq =====
    grade = st.session_state.grade
    topic = st.session_state.topic
    flow_sig = (grade, topic)
    need_reset = (st.session_state.get("_flow_sig") != flow_sig) or (not st.session_state.seq)

    if need_reset:
        st.session_state["_flow_sig"] = flow_sig
        pool = [
            q for q in structure.get(int(grade), {}).get(topic, [])
            if str(q.get("question_type","MCQ")).upper() == "MCQ" or "options" in q
        ]
        seq: List[dict] = list(pool)
        if db is not None and pool:
            ranks = _rank_qids_by_retrieval(db, grade, topic, k=max(TOP_K_RETRIEVED * 6, len(pool)))
            level_order = {"easy": 0, "medium": 1, "hard": 2}
            def s_key(q: dict):
                qid = q.get("question_id","")
                lvl = normalize_level(q.get("level",""))
                return (level_order.get(lvl, 99), ranks.get(qid, 10_000), qid)
            pool.sort(key=s_key)
            pool = _dedup_by_qid(pool)
            seq = pool[:TOP_K_RETRIEVED] or _dedup_by_qid(list(pool))
        else:
            seq = _dedup_by_qid(seq)
        st.session_state.seq = seq
        st.session_state.q_idx = 0
        st.session_state.mode = "main"
        st.session_state.fu_idx = 0
        st.session_state.history = []
        st.session_state.await_next = False
        st.session_state.feedback = {}
        st.session_state.nav_next = None
        st.session_state.mastered = False
        st.session_state.retry_count = 0
        st.session_state.setdefault("topic_mistakes", {})
        st.session_state["last_owl_msg"] = ""

    # ===== welcome + points bar =====
    if "welcomed" not in st.session_state:
        st.info("Welcome to EduWand 🪄 Let's start with an easy question.")
        st.session_state["welcomed"] = True

    st.session_state.setdefault("points", 0)
    st.markdown(f"""
    <div style="
      background:linear-gradient(90deg,#fde68a {min(st.session_state['points'],100)}%,#f3f4f6 {max(0,100-st.session_state['points'])}%);
      border-radius:12px;
      padding:6px 10px;
      color:#78350f;
      font-weight:600;
      margin-bottom:1rem;
      border:1px solid #fcd34d;
    ">
      ✨ Magic Points: {st.session_state['points']}
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.seq:
        st.info("No MCQ found for this selection.")
        return

    state = FlowState()
    q = current_question(state)
    if q is None:
        st.success("✨ Wow! You reached the end here. Pick a new grade or topic and let the magic wand continue 🪄")
        return

    level_str = normalize_level(q.get("level", "")).capitalize()
    level_color = {"easy": "#ecfccb", "medium": "#dbeafe", "hard": "#fee2e2"}
    bg = level_color.get(normalize_level(q.get("level","")), "#f8fafc")

    # header card
    st.markdown(f"""
    <div style="
        background:{bg};
        border:1px solid #e2e8f0;
        border-radius:14px;
        padding:10px 14px;
        margin-bottom:0.75rem;
        display:flex;
        gap:10px;
        align-items:center;
        justify-content:space-between;
    ">
      <div>
        <div style="font-size:0.75rem;color:#64748b;">Current practice</div>
        <div style="font-weight:600;">Grade {grade} • {topic} • {level_str}</div>
      </div>
      <div style="font-size:0.75rem;color:#475569;">
        {state.q_idx + 1} / {len(state.seq)}
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='question-card'>", unsafe_allow_html=True)
    stem = q.get("stem", "(no text)")
    st.markdown(f"**Q:** {stem}")

    options = q.get("options", {})
    if not isinstance(options, dict):
        letters = ["A","B","C","D","E","F"]
        options = {letters[i]: str(v) for i, v in enumerate(options[:len(letters)])}

    qid = q.get("question_id", f"q_{state.q_idx}_{state.mode}_{state.fu_idx}")
    radio_key = f"opt_{qid}_{state.mode}_{state.q_idx}_try{st.session_state.get('retry_count', 0)}"
    radio_disabled = bool(st.session_state.get("await_next", False))

    try:
        selected = st.radio(
            "Choose one:",
            options=list(options.keys()),
            format_func=lambda k: f"{k}) {options[k]}",
            key=radio_key,
            index=None,
            disabled=radio_disabled,
        )
    except TypeError:
        selected = st.radio(
            "Choose one:",
            options=list(options.keys()),
            format_func=lambda k: f"{k}) {options[k]}",
            key=radio_key,
            index=0,
            disabled=radio_disabled,
        )

    b1, b2, b3 = st.columns([1,1,1])
    with b1:
        submit_label = "Next" if st.session_state.get("await_next") else "Submit"
        submit_clicked = st.button(submit_label, width="stretch")
    with b2:
        skip_clicked = st.button("Skip", width="stretch")
    with b3:
        confused_clicked = st.button("I don't understand 😕", width="stretch")

    # learning helpers
    st.markdown("### Learning helpers")
    c_help1, c_help2 = st.columns(2)
    with c_help1:
        explain_clicked = st.button(f"🚀 Strategy Spark — {topic}", key="explain_topic_btn", width="stretch")
    with c_help2:
        story_clicked = st.button(f"📖🪄 Magic Story — {topic}", key="story_topic_btn", width="stretch")

    # RAG helper generation
    base_item = state.seq[state.q_idx]
    skills = base_item.get("skills", []) if isinstance(base_item, dict) else []
    bloom  = base_item.get("bloom", [])  if isinstance(base_item, dict) else []
    level_for_prompt = normalize_level(base_item.get("level", ""))

    exp_key  = f"topic_explanation::{grade}::{topic}"
    show_exp = f"show_topic_explanation::{grade}::{topic}"
    if explain_clicked:
        try:
            if _RAG_AVAILABLE:
                exp_text = rag_core.generate_topic_explanation(
                    topic=topic, grade=grade, db=st.session_state.get("db"),
                    skills=skills, bloom=bloom, level=level_for_prompt,
                )
            else:
                exp_text = "Strategy Spark is temporarily unavailable (RAG disabled)."
            st.session_state[exp_key] = exp_text
        except Exception as e:
            st.session_state[exp_key] = f"Explanation unavailable: {e}"
        st.session_state[show_exp] = True
        st.rerun()

    if st.session_state.get(show_exp, False):
        st.markdown("**🚀 Strategy Spark**")
        exp_text = st.session_state.get(exp_key, "")
        if exp_text:
            with st.expander("Click to view", expanded=True):
                st.write(exp_text)
        else:
            st.info("No explanation available for this topic yet.")

    story_key = f"topic_story::{grade}::{topic}"
    show_story = f"show_topic_story::{grade}::{topic}"
    if story_clicked:
        try:
            if _RAG_AVAILABLE:
                story_text = rag_core.generate_topic_story(
                    topic=topic, grade=grade, db=st.session_state.get("db"),
                    skills=skills, bloom=bloom, level=level_for_prompt,
                )
            else:
                story_text = "Magic Story is temporarily unavailable (RAG disabled)."
            st.session_state[story_key] = story_text
        except Exception as e:
            st.session_state[story_key] = f"Story unavailable: {e}"
        st.session_state[show_story] = True
        st.rerun()

    if st.session_state.get(show_story, False):
        st.markdown("**📖🪄 Magic Story**")
        story_text = st.session_state.get(story_key, "")
        if story_text:
            with st.expander("Click to read", expanded=True):
                st.write(story_text)
        else:
            st.info("No story available yet for this topic.")

    # show owl message from last submit (persisted)
    if st.session_state.get("last_owl_msg"):
        st.markdown(
            f"<div style='margin-top:6px;font-size:1rem;color:#0f172a;'>{st.session_state['last_owl_msg']}</div>",
            unsafe_allow_html=True,
        )

    # show AI feedback blocks (the ones that disappeared)
    show_feedback_block(qid)
    show_ai_feedback_block(qid)

    # "I don't understand"
    if confused_clicked:
        save_answer(
            session_id=st.session_state["session_id"],
            grade=st.session_state.get("grade"),
            topic=st.session_state.get("topic"),
            stem=q.get("stem", ""),
            user_answer="",
            is_correct=False,
            level=q.get("level", ""),
            points_after=st.session_state.get("points", 0),
            reason="confusing",
        )
        st.info("Thanks! We'll show this to the teacher.")

    # Skip
    if skip_clicked:
        st.session_state.q_idx += 1
        st.session_state.mode = "main"
        st.session_state.fu_idx = 0
        st.session_state.await_next = False
        st.session_state.feedback = {}
        st.session_state.nav_next = None
        st.session_state.mastered = False
        st.session_state.retry_count = 0
        st.session_state["last_owl_msg"] = ""
        st.rerun()

    # Submit / Next
    if submit_clicked:
        if st.session_state.get("await_next"):
            nav = st.session_state.get("nav_next")
            if nav == "ENTER_FU_FIRST":
                st.session_state.mode = "followup"
                st.session_state.fu_idx = 0
                st.session_state.await_next = False
                st.session_state.feedback = {}
                st.session_state.nav_next = None
                st.session_state["last_owl_msg"] = ""
                st.rerun()
            elif nav == "NEXT_FU":
                st.session_state.mode = "followup"
                st.session_state.fu_idx += 1
                st.session_state.await_next = False
                st.session_state.feedback = {}
                st.session_state.nav_next = None
                st.session_state["last_owl_msg"] = ""
                st.rerun()
            elif nav == "RETRY_MAIN":
                st.session_state.mode = "main"
                st.session_state.fu_idx = 0
                st.session_state.retry_count = st.session_state.get("retry_count", 0) + 1
                st.session_state.await_next = False
                st.session_state.feedback = {}
                st.session_state.nav_next = None
                st.session_state["last_owl_msg"] = ""
                st.rerun()
            elif nav == "NEXT_MAIN":
                st.session_state.q_idx += 1
                st.session_state.mode = "main"
                st.session_state.fu_idx = 0
                st.session_state.mastered = False
                st.session_state.retry_count = 0
                st.session_state.await_next = False
                st.session_state.feedback = {}
                st.session_state.nav_next = None
                st.session_state["last_owl_msg"] = ""
                st.rerun()
        else:
            if selected is None:
                st.warning("Please select an option before submitting.")
            else:
                is_correct, correct_letter = check_answer(q, selected)

                # celebration + points
                if is_correct and st.session_state.mode == "main":
                    st.session_state["points"] = st.session_state.get("points", 0) + 10
                    st.balloons()
                    st.markdown(
                        """
                        <div style="margin-top:8px;background:rgba(250,204,21,0.12);
                        border:1px solid rgba(250,204,21,0.5);padding:10px 12px;border-radius:12px;">
                        ✨ Golden moment! +10 Magic Points
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    owl_msg = random.choice([
                        "🦉 EduWand: Brilliant! You're flying high!",
                        "🦉 EduWand: Sparkly smart! ✨",
                        "🦉 EduWand: You nailed it. Keep going!"
                    ])
                else:
                    owl_msg = random.choice([
                        "🦉 EduWand: Almost there, try again!",
                        "🦉 EduWand: Let's wave the wand and think 🪄",
                        "🦉 EduWand: Check the strategy button above 👆"
                    ])
                    tm = st.session_state.get("topic_mistakes", {})
                    tm[topic] = tm.get(topic, 0) + 1
                    st.session_state["topic_mistakes"] = tm
                    #if tm[topic] >= 2:
                        #st.warning(f"You seem to struggle with **{topic}**. Try the 🚀 Strategy Spark button above.")

                # save to DB
                save_answer(
                    session_id=st.session_state["session_id"],
                    grade=st.session_state.get("grade"),
                    topic=st.session_state.get("topic"),
                    stem=q.get("stem", ""),
                    user_answer=selected,
                    is_correct=is_correct,
                    level=q.get("level", ""),
                    points_after=st.session_state.get("points", 0),
                    reason=None,
                )

                # store owl message for next render
                st.session_state["last_owl_msg"] = owl_msg

                # store feedback
                st.session_state.history.append((qid, is_correct, st.session_state.mode == "followup", selected, correct_letter))
                st.session_state.feedback = {
                    "qid": qid,
                    "is_correct": is_correct,
                    "correct_letter": correct_letter,
                    "explanation": q.get("explanation"),
                    "tip": q.get("teacher_tip"),
                }
                st.session_state.await_next = True

                if st.session_state.mode == "main":
                    fu_list = q.get("follow_up_questions", []) or []
                    st.session_state.nav_next = "NEXT_MAIN" if is_correct else ("ENTER_FU_FIRST" if len(fu_list) > 0 else "RETRY_MAIN")
                    st.session_state.mastered = bool(is_correct)
                else:
                    base = st.session_state.seq[st.session_state.q_idx] if (0 <= st.session_state.q_idx < len(st.session_state.seq)) else {}
                    fu_list = (base.get("follow_up_questions") or [])
                    if is_correct:
                        st.session_state.mastered = True
                        st.session_state.nav_next = "NEXT_MAIN"
                    else:
                        st.session_state.nav_next = "NEXT_FU" if (st.session_state.fu_idx + 1 < len(fu_list)) else "RETRY_MAIN"
                        if st.session_state.nav_next == "RETRY_MAIN":
                            st.session_state.mastered = False
                st.rerun()

    # progress
    st.progress(min(1.0, (state.q_idx / max(1, len(state.seq)))))
    st.caption(f"Session: {st.session_state.sid[:8]} • {state.q_idx}/{len(state.seq)} main questions completed")


if __name__ == "__main__":
    main()
