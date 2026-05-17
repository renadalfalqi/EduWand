# rag_core.py — RAG utilities + LLM helpers (English-only outputs)

from __future__ import annotations

import os, json
from dataclasses import dataclass
from typing import Dict, List, Optional, Literal, Any
from pathlib import Path

# Vector store + embeddings
try:
    from langchain_community.vectorstores import FAISS
    #from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_huggingface import HuggingFaceEmbeddings

except Exception as e:
    raise ImportError(
        "Please install dependencies:\n"
        "pip install streamlit langchain langchain-community langchain-openai sentence-transformers faiss-cpu"
    ) from e

# Document type (LC v0.3+ compatibility)
try:
    from langchain_core.documents import Document  # type: ignore
except Exception:
    from langchain.docstore.document import Document  # type: ignore

# Optional chat models (OpenAI or Ollama via LangChain)
try:
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:
    ChatOpenAI = None  # type: ignore

try:
    from langchain_community.chat_models import ChatOllama  # type: ignore
except Exception:
    ChatOllama = None  # type: ignore

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate

OptionKey = Literal["A", "B", "C", "D"]

@dataclass
class MCQ:
    question_id: str
    grade: int
    topic: str
    level: str
    question_type: str
    variety_type: str
    stem: str
    options: Dict[OptionKey, str]
    answer: OptionKey
    explanation: str
    teacher_tip: str
    skills: List[str]
    bloom: List[str]
    follow_up_questions: Optional[List[Dict[str, Any]]] = None
    final_teacher_message: Optional[Dict[str, Any]] = None

# ----------------------------
# Level normalization (shared)
# ----------------------------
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

# ----------------------------
# Load curriculum JSON
# ----------------------------
def load_curriculum_from_json(path_or_file) -> List[MCQ]:
    if hasattr(path_or_file, "read"):
        raw = json.load(path_or_file)
    else:
        p = Path(str(path_or_file))
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    items = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    if not isinstance(items, list):
        raise ValueError('JSON must be a list or {"questions":[...]}')

    mcqs: List[MCQ] = []
    for o in items:
        _opts = o.get("options", {})
        if isinstance(_opts, list):
            letters = ["A", "B", "C", "D", "E", "F"]
            _opts = {letters[i]: str(v) for i, v in enumerate(_opts[:len(letters)])}
        mcqs.append(MCQ(
            question_id=str(o.get("question_id", "")),
            grade=int(o.get("grade", 1)),
            topic=str(o.get("topic", "")),
            level=str(o.get("level", "")),
            question_type=str(o.get("question_type", "")),
            variety_type=str(o.get("variety_type", "")),
            stem=str(o.get("stem", "")),
            options=_opts or {},
            answer=str(o.get("answer", "")).strip() or "A",
            explanation=str(o.get("explanation", "")),
            teacher_tip=str(o.get("teacher_tip", "")),
            skills=list(o.get("skills", []) or []),
            bloom=list(o.get("bloom", []) or []),
            follow_up_questions=list(o.get("follow_up_questions", []) or []),
            final_teacher_message=o.get("final_teacher_message"),
        ))
    return mcqs

def to_documents(mcqs: List[MCQ]) -> List[Document]:
    docs: List[Document] = []
    for q in mcqs:
        content = (
            f"Q: {q.stem}\n"
            f"A) {q.options.get('A','')}\nB) {q.options.get('B','')}\n"
            f"C) {q.options.get('C','')}\nD) {q.options.get('D','')}\n"
        )
        meta = {
            "question_id": q.question_id,
            "grade": q.grade,
            "topic": q.topic,
            "level": normalize_level(q.level),
            "question_type": q.question_type,
            "variety_type": q.variety_type,
            "answer": q.answer,
            "explanation": q.explanation,
            "teacher_tip": q.teacher_tip,
            "skills": q.skills,
            "bloom": q.bloom,
            "follow_up_questions": q.follow_up_questions or [],
        }
        docs.append(Document(page_content=content, metadata=meta))
    return docs

def build_or_load_index(json_path: str | Path, index_dir: str | Path,
                        model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Optional[FAISS]:
    from pathlib import Path as _P
    index_dir = _P(index_dir); index_dir.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    faiss_idx = index_dir / "index.faiss"
    pkl_idx = index_dir / "index.pkl"
    if faiss_idx.exists() and pkl_idx.exists():
        return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
    mcqs = load_curriculum_from_json(json_path)
    if not mcqs:
        return None
    docs = to_documents(mcqs)
    if not docs:
        return None
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(str(index_dir))
    return db

# -------------------------------------------
# LLM selection (OpenAI or Ollama via LC Chat)
# -------------------------------------------
def _get_llm(model: Optional[str] = None, temperature: float = 0.2):
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    if provider == "ollama":
        if ChatOllama is None:
            raise RuntimeError("Install langchain-community and ensure Ollama is running.")
        return ChatOllama(model=model, temperature=temperature)
    else:
        if ChatOpenAI is None:
            raise RuntimeError("Install langchain-openai or set LLM_PROVIDER=ollama.")
        return ChatOpenAI(model=model, temperature=temperature)

# -------------------------------------------
# Retrieval for grounding (R)
# -------------------------------------------
def retrieve_supporting_context(db, item: Dict[str, Any] | None, k: int = 3) -> str:
    if db is None:
        return ""
    try:
        topic = (item or {}).get("topic", "")
        skills = ", ".join((item or {}).get("skills", []) or [])
        bloom = ", ".join((item or {}).get("bloom", []) or [])
        q = f"{topic} {skills} {bloom} worked example explanation multiple-choice math"
        try:
            docs_scores = db.similarity_search_with_score(q, k=k)
            docs = [d for d, _ in docs_scores]
        except Exception:
            docs = db.similarity_search(q, k=k)
        def _lv(md): return normalize_level((md or {}).get("level", ""))
        e, m, h = [], [], []
        for d in docs:
            md = getattr(d, "metadata", {}) or {}
            (e if _lv(md) == "easy" else m if _lv(md) == "medium" else h).append(d)
        chunks: List[str] = []
        for doc in e + m + h:
            text = getattr(doc, "page_content", "") or ""
            first_newline = text.find("\n")
            snippet = text[:first_newline] if first_newline != -1 else text
            if snippet:
                chunks.append(snippet)
        return "\n\n".join(chunks[:k])
    except Exception:
        return ""

# ================== Explain Topic (Fun) — 🚀 Strategy Spark ==================
def _age_voice_for_explain(grade: int) -> str:
    try:
        g = int(grade)
    except:
        g = 3
    if g <= 2:
        return ("Very short, playful lines; tiny everyday objects (toys, snacks, animals); "
                "avoid big numbers; keep it warm and exciting.")
    elif g <= 4:
        return ("Short, friendly lines; school/friends/coins/examples; simple mental images; "
                "light humor; energetic pace.")
    else:
        return ("Clear, confident lines; real-life situations (time, money, games); "
                "encouraging tone; spark independence.")

def _strategy_menu_by_topic(topic: str) -> list[str]:
    t = (topic or "").lower()
    if "addition" in t:
        menu = ["Count On", "Make Ten", "Number Line Jumps", "Use Cubes or Dots"]
    elif "subtraction" in t:
        menu = ["Count Back", "Think ‘Missing Part’", "Number Line Backwards", "Draw & Cross Out"]
    elif "multiplication" in t:
        menu = ["Equal Groups", "Skip Counting", "Array Model", "Area Model"]
    elif "division" in t:
        menu = ["Sharing Fairly", "Repeated Subtraction", "Equal Groups → How many?", "Array Split"]
    elif "fractions" in t:
        menu = ["Equal Parts First", "Fraction Strips/Pie", "Benchmark 1/2", "Compare by Same Whole"]
    elif "time" in t:
        menu = ["Hour then Minutes", "Skip by 5s", "Draw Clock", "Before/After Anchor"]
    elif ("money" in t) or ("currency" in t):
        menu = ["Greedy Count-Up", "Group by 10s", "Make a Riyal", "Price + Change"]
    elif "place value" in t:
        menu = ["Ones→Tens→Hundreds", "Expand & Rebuild", "Base-10 Blocks", "Compare by Highest Place"]
    elif "measurement" in t:
        menu = ["Estimate then Measure", "Unit Strips", "Compare Lengths", "Benchmarks (cm/m)"]
    elif "geometry" in t:
        menu = ["Spot Shapes", "Count Sides & Corners", "Fold/Symmetry", "Sort by Rules"]
    else:
        menu = ["Picture It", "Use a Simple Model", "Try a Friendly Number", "Explain in Your Words"]
    return menu[:3]

def _bloom_focus_line(bloom: list[str] | None) -> str:
    bset = {str(x).strip().lower() for x in (bloom or [])}
    order = ["remember","understand","apply","analyze","evaluate","create"]
    chosen = [b for b in order if b in bset] or list(bset)[:2]
    if not chosen:
        chosen = ["understand","apply"]
    verb = {
        "remember": "recall key facts",
        "understand": "explain ideas simply",
        "apply": "use it in a tiny real-life task",
        "analyze": "spot patterns and compare",
        "evaluate": "check if your idea makes sense",
        "create": "invent your own example",
    }
    return " • ".join(verb.get(x, x) for x in chosen)

_EXPLAIN_FUN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a cheerful K–6 math coach. Produce an ENGLISH-ONLY, FUN micro-coaching note "
     "that teaches different ways to solve the topic WITHOUT revealing any final numeric answers. "
     "No LaTeX, no code fences, no equations with '='. Keep it lively and concise."),
    ("human",
     "Grade: {grade}\n"
     "Topic: {topic}\n"
     "Level: {level}\n"
     "SuggestedStrategies: {strategy_text}\n"
     "KeySkills: {skills_text}\n"
     "BloomFocus: {bloom_line}\n"
     "AgeVoice: {age_voice}\n"
     "Context (optional snippets):\n{context}\n\n"
     "Write a playful micro-coaching piece with EXACT sections and short lines:\n"
     "Title:\n"
     "Try it this way:\n"
     "Or try this:\n"
     "One more idea:\n"
     "Why it works:\n"
     "Skill gains:\n"
     "You choose:\n"
     "Rules: Make each section 1–2 very short lines. Use child-friendly words and a tiny story vibe. "
     "Tie strategies to the Topic. Mention KeySkills. Use BloomFocus in 'Skill gains'. "
     "Do NOT show specific numeric answers. No step-by-step for the dataset’s exact question."
    )
])

def generate_topic_explanation(
    topic: str,
    grade: int,
    db=None,
    skills: Optional[List[str]] = None,
    bloom: Optional[List[str]] = None,
    level: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    # Optional RAG context (vocabulary/tone only)
    context = ""
    if db is not None:
        try:
            q_item = {"topic": topic, "skills": skills or [], "bloom": bloom or []}
            context = retrieve_supporting_context(db, q_item, k=4)
        except Exception:
            context = ""
    age_voice = _age_voice_for_explain(grade)
    strategy_text = ", ".join(_strategy_menu_by_topic(topic))
    skills_text = ", ".join(skills or [])
    bloom_line = _bloom_focus_line(bloom or [])
    lvl = (level or "").strip().lower() or "easy"
    try:
        llm = _get_llm(model=model, temperature=temperature)
        vars_dict = {
            "grade": grade,
            "topic": topic,
            "level": lvl,
            "strategy_text": strategy_text,
            "skills_text": skills_text,
            "bloom_line": bloom_line,
            "age_voice": age_voice,
            "context": context,
        }
        resp = llm.invoke(_EXPLAIN_FUN_PROMPT.format_messages(**vars_dict))
        text = (getattr(resp, "content", "") or "").strip()
        if text:
            return text
    except Exception:
        pass
    # Fallback
    return (
        f"Title: Let’s explore {topic} in fun ways!\n\n"
        "Try it this way:\nUse a small picture or blocks to see what’s happening.\n\n"
        "Or try this:\nJump on a number line or break the task into friendlier parts.\n\n"
        "One more idea:\nTell a tiny story with coins, snacks, or toys to model it.\n\n"
        "Why it works:\nYou turn the idea into something you can see and compare.\n\n"
        f"Skill gains:\n{bloom_line} • build confidence • talk math in simple words.\n\n"
        "You choose:\nPick the way that feels smooth today—and teach it to a friend!"
    )

# ================== 📖🪄 Magic Story — story-only (age & topic guarded) ==================
def _age_band(grade: int) -> dict:
    g = int(grade) if str(grade).isdigit() else 3
    if g <= 2:
        return {"lines_min": 3, "lines_max": 5, "words_max": 14,
                "themes": ["animals", "toys", "snacks", "colors"],
                "num_cap": 20, "tone": "very warm and playful"}
    elif g <= 4:
        return {"lines_min": 3, "lines_max": 6, "words_max": 18,
                "themes": ["school", "friends", "coins", "sports", "classroom objects"],
                "num_cap": 100, "tone": "friendly, curious"}
    else:
        return {"lines_min": 4, "lines_max": 6, "words_max": 22,
                "themes": ["time", "money", "team games", "everyday problem"],
                "num_cap": 1000, "tone": "confident, encouraging"}

def _topic_terms(topic: str, skills: list[str] | None) -> list[str]:
    t = (topic or "").lower()
    base = [t]
    synonyms = {
        "addition": ["add", "plus", "+"],
        "subtraction": ["subtract", "minus", "-"],
        "fractions": ["fraction", "half", "quarter"],
        "time": ["clock", "hour", "minute"],
        "money": ["coin", "price", "change", "riyal", "sar"],
        "place value": ["ones", "tens", "hundreds"],
        "multiplication": ["times", "groups", "×", "*"],
        "division": ["share", "split", "÷", "/"],
        "measurement": ["length", "centimeter", "meter", "weight"],
        "geometry": ["shape", "side", "corner", "angle"],
    }
    for k, v in synonyms.items():
        if k in t:
            base += v
    if skills:
        base += [s.lower() for s in skills]
    uniq = []
    for w in base:
        w = (w or "").strip()
        if len(w) > 2 and w not in uniq:
            uniq.append(w)
    return uniq[:6]

def _contains_any(text: str, words: list[str]) -> bool:
    tl = (text or "").lower()
    return any(w in tl for w in (words or []))

def _story_style_by_grade(grade: int) -> str:
    band = _age_band(grade)
    return (
        f"English-only. {band['tone']}. "
        f"Write {band['lines_min']}–{band['lines_max']} short lines. "
        f"Max {band['words_max']} words per line. "
        f"Use child-friendly themes only: {', '.join(band['themes'])}. "
        f"Keep numbers <= {band['num_cap']}."
    )

def _bloom_mood(bloom_tags):
    bset = {str(x).strip().lower() for x in (bloom_tags or [])}
    if "create" in bset: return "inventive, imaginative"
    if "apply" in bset: return "active, hands-on"
    if "analyze" in bset: return "pattern-spotting"
    if "evaluate" in bset: return "thoughtful"
    if "remember" in bset: return "gentle"
    if "understand" in bset: return "clear"
    return "playful"

def _apply_age_guard(text: str, grade: int) -> str:
    band = _age_band(grade)
    max_lines, max_words = band["lines_max"], band["words_max"]
    raw_lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    safe: list[str] = []
    for ln in raw_lines:
        words = ln.split()
        while words:
            chunk = words[:max_words]
            words = words[max_words:]
            safe.append(" ".join(chunk))
            if len(safe) >= max_lines:
                # If we ran out of line budget, hint that we truncated.
                if words:
                    safe[-1] = safe[-1].rstrip(".!?") + " ..."
                break
        if len(safe) >= max_lines:
            break
    return "\n\n".join(safe[:max_lines])

_STORY_BEATS_PROMPT = ChatPromptTemplate.from_messages([
  ("system",
   "You are a playful K–6 children's storyteller for MATH topics. "
   "Write ONE flowing micro-story in ENGLISH ONLY that makes the topic clear and lovable. "
   "STRICT: STORY ONLY (no steps, no hints, no answers), no equations, no '='. "
   "Length: 3–6 SHORT lines, age-appropriate tone & vocabulary."),
  ("human",
   "Grade: {grade}\n"
   "Topic: {topic}\n"
   "Level: {level}\n"
   "KeySkills (to inspire the theme, not to teach): {skills_text}\n"
   "BloomFocus: {bloom_mood}\n"
   "AgeStyle: {style_hint}\n"
   "MustUseTerms: {must_terms}\n"
   "Context (snippets, optional):\n{context}\n\n"
   "Inside the story, cover these LEARNING BEATS naturally:\n"
   "- Hook that grabs attention.\n"
   "- Gentle sense of what the topic means (1 sentence, inside the story).\n"
   "- Two in-context scenes that show it (no calculations).\n"
   "- A common mistake is noticed and fixed narratively.\n"
   "- 2–3 tiny reflection questions woven in (no answers).\n"
   "End with a playful invitation. Include at least TWO words from MustUseTerms.")
])

def generate_topic_story(
    topic: str,
    grade: int,
    db=None,
    skills: Optional[List[str]] = None,
    bloom: Optional[List[str]] = None,
    level: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    # Optional RAG context (vocabulary/tone only)
    context = ""
    if db is not None:
        try:
            q_item = {"topic": topic, "skills": skills or [], "bloom": bloom or []}
            context = retrieve_supporting_context(db, q_item, k=3)
        except Exception:
            context = ""
    style_hint = _story_style_by_grade(grade)
    mood = _bloom_mood(bloom or [])
    skills_text = ", ".join(skills or [])
    lvl = (level or "").strip().lower() or "easy"
    must_terms = _topic_terms(topic, skills or [])

    def _try_once():
        llm = _get_llm(model=model, temperature=temperature)
        vars_dict = {
            "grade": grade, "topic": topic, "level": lvl,
            "skills_text": skills_text, "bloom_mood": mood,
            "style_hint": style_hint, "must_terms": ", ".join(must_terms),
            "context": context,
        }
        resp = llm.invoke(_STORY_BEATS_PROMPT.format_messages(**vars_dict))
        return (getattr(resp, "content", "") or "").strip()

    text = ""
    try:
        text = _try_once()
        if not _contains_any(text, must_terms):
            text = _try_once()  # retry if off-topic
    except Exception:
        text = ""

    if text:
        text = _apply_age_guard(text, grade)

    if not text:
        band = _age_band(grade)
        story = [
            f"In a {topic} adventure, friends play with {band['themes'][0]} and giggle under the sun.",
            "They notice fair-and-fun number ideas showing up in their game.",
            "A tiny mix-up appears, but they nudge it kindly back on track.",
            "What would YOU try next to make the scene even more fun?",
        ]
        text = "\n\n".join(story[:band["lines_max"]])
    return text

# ------------------------------------
# Generative feedback (post-submit AI)
# ------------------------------------
class GenFeedback(BaseModel):
    hint: str = Field(default="")
    worked_solution: str = Field(default="")
    option_rationales: Dict[str, str] = Field(default_factory=dict)

_GEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a precise math tutor for K-6. Return JSON with keys: "
     "hint, worked_solution, option_rationales (A/B/C/D). Keep it short and friendly. English only."),
    ("human",
     "Grade: {grade}\n"
     "Topic: {topic}\n"
     "Level: {level}\n"
     "Skills: {skills}\n"
     "Bloom: {bloom}\n"
     "Stem: {stem}\n"
     "Options:\n{options_text}\n"
     "CorrectAnswer: {answer_letter}\n"
     "StudentChoice: {student_choice}\n"
     "DatasetExplanation: {dataset_explanation}\n")
])

def _invoke_json(prompt: ChatPromptTemplate, llm, variables: Dict[str, Any], model: type[BaseModel]) -> BaseModel:
    resp = llm.invoke(prompt.format_messages(**variables))
    text = (getattr(resp, "content", "") or "").strip()
    import json as _json
    try:
        data = _json.loads(text)
    except Exception:
        try:
            start = text.find("{"); end = text.rfind("}")
            data = _json.loads(text[start:end+1]) if start != -1 and end != -1 else {}
        except Exception:
            data = {}
    try:
        return model(**data)
    except ValidationError:
        return model()

def generate_feedback_for_item(item: Dict[str, Any], student_choice: str, db=None, model: str = None, temperature: float = 0.2) -> GenFeedback:
    options = item.get("options", {})
    letters = ["A", "B", "C", "D", "E", "F"]
    options = {k: str(options.get(k, "")) for k in options} if isinstance(options, dict) else \
              {letters[i]: str(v) for i, v in enumerate(options[:len(letters)])}
    options_text = "\n".join([f"{L}. {options.get(L,'')}" for L in ["A","B","C","D"] if options.get(L, "")])

    _ = retrieve_supporting_context(db, item, k=3) if db is not None else ""

    llm = _get_llm(model=model, temperature=temperature)
    vars_dict = {
        "grade": item.get("grade", ""),
        "topic": item.get("topic", ""),
        "level": item.get("level", ""),
        "skills": ", ".join(item.get("skills", []) or []),
        "bloom": ", ".join(item.get("bloom", []) or []),
        "stem": item.get("stem", ""),
        "options_text": options_text,
        "answer_letter": item.get("answer", ""),
        "student_choice": student_choice,
        "dataset_explanation": item.get("explanation", "") or "",
    }
    return _invoke_json(_GEN_PROMPT, llm, vars_dict, GenFeedback)
