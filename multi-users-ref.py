"""
멀티유저/멀티세션 RAG 챗봇 — Supabase Auth + Supabase(세션/벡터) + OpenAI(임베딩/채팅)

- 실행: streamlit run multi-users-ref.py
- 배포(Secrets): SUPABASE_URL, SUPABASE_ANON_KEY
- API Key: .env 대신 사이드바 상단에서 입력 (OpenAI/Anthropic/Gemini)
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Generator, Iterable

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# 로깅
# ---------------------------------------------------------------------------
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"multi_users_{datetime.now():%Y%m%d}.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
for _name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------
APP_TITLE = "PDF 기반 멀티유저 멀티세션 RAG 챗봇"
EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
VECTOR_BATCH = 10
MATCH_K = 8


def _load_local_dotenv_if_present() -> None:
    """
    Streamlit Cloud는 Secrets가 환경변수로 주입되므로 별도 로딩이 필요 없습니다.
    로컬 실행에서는 .env가 있어도 자동 로딩되지 않기 때문에(의존성 제거),
    최소한의 파서로 .env를 읽어 os.environ에 채웁니다.
    """

    # 이미 환경변수로 주입된 경우(예: Streamlit Cloud, OS 설정)에는 건드리지 않음
    if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_ANON_KEY"):
        return

    # repo 루트의 .env를 우선 탐색 (현재 파일: 7.MultiService/code/..)
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
        Path(__file__).resolve().parents[3] / ".env",
    ]
    env_path = next((p for p in candidates if p.is_file()), None)
    if not env_path:
        return

    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        # 로컬 편의 기능이므로 실패해도 앱을 막지 않음
        pass


def _require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(
            f"환경 변수 {name} 가 설정되어 있지 않습니다. Streamlit Cloud Secrets 또는 로컬 환경변수를 확인하세요."
        )
    return v


def _set_runtime_keys(openai_key: str, anthropic_key: str, gemini_key: str) -> None:
    # .env 대신 런타임에서만 사용 (세션 종료 시 파기)
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
    if gemini_key:
        os.environ["GOOGLE_API_KEY"] = gemini_key


def get_supabase(access_token: str | None = None, refresh_token: str | None = None) -> Client:
    url = _require_env("SUPABASE_URL")
    key = _require_env("SUPABASE_ANON_KEY")
    sb = create_client(url, key)
    if access_token:
        # RLS(auth.uid()) 활성화를 위해 토큰을 최대한 확실히 주입
        try:
            if refresh_token and hasattr(sb, "auth") and hasattr(sb.auth, "set_session"):
                sb.auth.set_session(access_token, refresh_token)
        except Exception:
            pass
        try:
            if hasattr(sb, "postgrest") and hasattr(sb.postgrest, "auth"):
                sb.postgrest.auth(access_token)
        except Exception:
            pass
    return sb


@st.cache_resource
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=_require_env("OPENAI_API_KEY"))


def get_llm_stream(model_name: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name,
        temperature=0.7,
        streaming=True,
        openai_api_key=_require_env("OPENAI_API_KEY"),
    )


def get_llm_invoke(model_name: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name,
        temperature=0.7,
        streaming=False,
        openai_api_key=_require_env("OPENAI_API_KEY"),
    )


def remove_separators(text: str) -> str:
    text = re.sub(r"~~[^~]*~~", "", text)
    text = re.sub(r"(?m)^\s*(---+|===+|___+)\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_sessions(sb: Client) -> list[dict[str, Any]]:
    r = sb.table("chat_sessions").select("id, title, created_at").order("created_at", desc=True).execute()
    return r.data or []


def ensure_session_row(sb: Client, session_id: str, title: str) -> None:
    sb.table("chat_sessions").upsert({"id": session_id, "title": title}, on_conflict="id").execute()


def sync_messages(sb: Client, session_id: str, messages: list[dict[str, str]]) -> None:
    sb.table("chat_messages").delete().eq("session_id", session_id).execute()
    if not messages:
        return
    rows = [{"session_id": session_id, "role": m["role"], "content": m["content"]} for m in messages]
    sb.table("chat_messages").insert(rows).execute()


def load_messages(sb: Client, session_id: str) -> list[dict[str, str]]:
    r = (
        sb.table("chat_messages")
        .select("role, content, created_at")
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    out: list[dict[str, str]] = []
    for row in r.data or []:
        out.append({"role": row["role"], "content": row["content"]})
    return out


def insert_vectors_batch(
    sb: Client,
    session_id: str,
    file_name: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> None:
    for i in range(0, len(chunks), VECTOR_BATCH):
        batch_c = chunks[i : i + VECTOR_BATCH]
        batch_e = embeddings[i : i + VECTOR_BATCH]
        rows = []
        for text, emb in zip(batch_c, batch_e):
            rows.append(
                {
                    "session_id": session_id,
                    "file_name": file_name,
                    "content": text,
                    "metadata": {"source": file_name},
                    "embedding": emb,
                }
            )
        sb.table("vector_documents").insert(rows).execute()


def rpc_match(sb: Client, session_id: str, query_embedding: list[float], match_count: int) -> list[Document]:
    try:
        r = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": match_count,
                "filter_session_id": session_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in r.data or []:
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata={"file_name": row.get("file_name"), "session_id": row.get("session_id")},
                )
            )
        return docs
    except Exception as e:
        logging.warning("RPC match_vector_documents 실패, 대체 로드 사용: %s", e)
        return fallback_context(sb, session_id)


def fallback_context(sb: Client, session_id: str) -> list[Document]:
    r = sb.table("vector_documents").select("content, file_name, metadata").eq("session_id", session_id).limit(20).execute()
    docs: list[Document] = []
    for row in r.data or []:
        docs.append(
            Document(
                page_content=row.get("content") or "",
                metadata={"file_name": row.get("file_name"), **(row.get("metadata") or {})},
            )
        )
    return docs


def list_vector_file_names(sb: Client, session_id: str) -> list[str]:
    r = sb.table("vector_documents").select("file_name").eq("session_id", session_id).execute()
    names: set[str] = set()
    for row in r.data or []:
        fn = row.get("file_name")
        if fn:
            names.add(fn)
    return sorted(names)


def delete_session(sb: Client, session_id: str) -> None:
    sb.table("chat_sessions").delete().eq("id", session_id).execute()


def generate_session_title(model_name: str, user_text: str, assistant_text: str) -> str:
    llm = get_llm_invoke(model_name)
    prompt = (
        "다음은 챗봇의 첫 질문과 첫 답변입니다. 이 대화를 요약하는 짧은 세션 제목을 한 줄로만 출력하세요. "
        "20자 이내 한국어, 따옴표나 부가 설명 없이 제목만.\n\n"
        f"질문: {user_text[:2000]}\n\n답변: {assistant_text[:2000]}"
    )
    msg = llm.invoke(prompt)
    title = (msg.content or "").strip().split("\n")[0].strip()
    return title[:120] if title else "새 세션"


def suggest_followups(model_name: str, question: str, answer: str) -> str:
    llm = get_llm_invoke(model_name)
    prompt = (
        "위 대화를 바탕으로 사용자가 다음에 물어보면 좋을 질문을 정확히 3개를 한국어로 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n\n"
        f"사용자 질문:\n{question}\n\n답변:\n{answer[:4000]}"
    )
    msg = llm.invoke(prompt)
    return (msg.content or "").strip()


def clone_session_with_title(sb: Client, source_session_id: str, messages: list[dict[str, str]], title: str) -> str:
    new_id = str(uuid.uuid4())
    sb.table("chat_sessions").insert({"id": new_id, "title": title}).execute()
    if messages:
        rows = [{"session_id": new_id, "role": m["role"], "content": m["content"]} for m in messages]
        sb.table("chat_messages").insert(rows).execute()
    r = sb.table("vector_documents").select("file_name, content, metadata, embedding").eq("session_id", source_session_id).execute()
    batch: list[dict[str, Any]] = []
    for row in r.data or []:
        batch.append(
            {
                "session_id": new_id,
                "file_name": row["file_name"],
                "content": row.get("content"),
                "metadata": row.get("metadata") or {},
                "embedding": row["embedding"],
            }
        )
    for i in range(0, len(batch), VECTOR_BATCH):
        sb.table("vector_documents").insert(batch[i : i + VECTOR_BATCH]).execute()
    return new_id


def process_pdf_upload(sb: Client, session_id: str, uploaded_name: str, tmp_path: str) -> int:
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    texts: list[str] = []
    for p in pages:
        for t in splitter.split_text(p.page_content):
            if t.strip():
                texts.append(t.strip())
    if not texts:
        return 0
    emb = get_embeddings()
    vectors = emb.embed_documents(texts)
    insert_vectors_batch(sb, session_id, uploaded_name, texts, vectors)
    return len(texts)


def build_rag_context(sb: Client, session_id: str, query: str) -> str:
    emb = get_embeddings()
    qv = emb.embed_query(query)
    docs = rpc_match(sb, session_id, qv, MATCH_K)
    if not docs:
        return ""
    parts = []
    for i, d in enumerate(docs, 1):
        fn = d.metadata.get("file_name", "")
        parts.append(f"[{i}] ({fn})\n{d.page_content}")
    return "\n\n".join(parts)


def init_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "session_id": str(uuid.uuid4()),
        "model_name": "gpt-4o-mini",
        "pending_auto_title": True,
        "select_prev": "— 선택 —",
        "needs_reply": False,
        # auth / keys
        "openai_api_key": "",
        "anthropic_api_key": "",
        "gemini_api_key": "",
        "auth_email": "",
        "auth_password": "",
        "access_token": None,
        "refresh_token": None,
        "user_email": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_ref_css() -> None:
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child { background-color: #ff69b4; color: #ffffff; }
.chat-user { background: rgba(255,105,180,0.12); padding: 0.75rem; border-radius: 8px; margin: 0.4rem 0; }
.chat-bot { background: rgba(31,119,180,0.1); padding: 0.75rem; border-radius: 8px; margin: 0.4rem 0; }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<div style="text-align:center;">
  <span style="font-size:2.4rem !important; font-weight:800;">
    <span style="color:#1f77b4 !important;">PDF 기반</span>
    <span style="color:#ffd700 !important;"> 멀티유저 멀티세션</span>
    <span style="color:#ff69b4 !important;"> RAG 챗봇</span>
  </span>
</div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def to_lc_messages(system_prompt: str, messages: list[dict[str, str]]) -> list:
    out: list = [SystemMessage(content=system_prompt)]
    for m in messages:
        if m["role"] == "user":
            out.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            out.append(AIMessage(content=m["content"]))
    return out


def stream_answer(model_name: str, system_prompt: str, messages: list[dict[str, str]]) -> Generator[str, None, None]:
    llm = get_llm_stream(model_name)
    lc_messages = to_lc_messages(system_prompt, messages)
    for chunk in llm.stream(lc_messages):
        if isinstance(chunk, AIMessageChunk) and chunk.content:
            yield str(chunk.content)
        elif hasattr(chunk, "content") and chunk.content:
            yield str(chunk.content)


def logout() -> None:
    st.session_state.access_token = None
    st.session_state.refresh_token = None
    st.session_state.user_email = None
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.pending_auto_title = True
    st.session_state.needs_reply = False
    st.session_state.select_prev = "— 선택 —"


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📚", layout="wide")
    init_state()
    apply_ref_css()

    _load_local_dotenv_if_present()

    render_header()

    with st.sidebar:
        st.markdown("### API Key 입력 (.env 대신)")
        st.session_state.openai_api_key = st.text_input("OpenAI API Key", type="password", value=st.session_state.openai_api_key)
        st.session_state.anthropic_api_key = st.text_input(
            "Anthropic API Key", type="password", value=st.session_state.anthropic_api_key
        )
        st.session_state.gemini_api_key = st.text_input("Gemini API Key", type="password", value=st.session_state.gemini_api_key)
        _set_runtime_keys(st.session_state.openai_api_key, st.session_state.anthropic_api_key, st.session_state.gemini_api_key)

        st.markdown("### 로그인 / 회원가입 (Supabase)")
        st.session_state.auth_email = st.text_input("Login ID (Email)", value=st.session_state.auth_email, placeholder="you@example.com")
        st.session_state.auth_password = st.text_input("Password", type="password", value=st.session_state.auth_password)

        auth_cols = st.columns(3)
        with auth_cols[0]:
            if st.button("회원가입"):
                try:
                    sb_anon = get_supabase()
                    sb_anon.auth.sign_up({"email": st.session_state.auth_email, "password": st.session_state.auth_password})
                    st.success("회원가입 요청이 완료되었습니다. (이메일 인증이 설정된 경우 메일을 확인하세요)")
                except Exception as e:
                    st.error(f"회원가입 실패: {e}")

        with auth_cols[1]:
            if st.button("로그인"):
                try:
                    sb_anon = get_supabase()
                    res = sb_anon.auth.sign_in_with_password(
                        {"email": st.session_state.auth_email, "password": st.session_state.auth_password}
                    )
                    session = getattr(res, "session", None) or getattr(res, "data", None) or None
                    access_token = getattr(session, "access_token", None) if session else None
                    refresh_token = getattr(session, "refresh_token", None) if session else None
                    user = getattr(res, "user", None) or (getattr(session, "user", None) if session else None)
                    email = getattr(user, "email", None) if user else st.session_state.auth_email

                    if not access_token:
                        raise RuntimeError("access_token 을 받지 못했습니다. Supabase Auth 설정을 확인하세요.")

                    st.session_state.access_token = access_token
                    st.session_state.refresh_token = refresh_token
                    st.session_state.user_email = email

                    st.session_state.messages = []
                    st.session_state.session_id = str(uuid.uuid4())
                    st.session_state.pending_auto_title = True
                    st.session_state.needs_reply = False
                    st.session_state.select_prev = "— 선택 —"
                    st.success("로그인 성공")
                    st.rerun()
                except Exception as e:
                    st.error(f"로그인 실패: {e}")

        with auth_cols[2]:
            if st.button("로그아웃"):
                logout()
                st.success("로그아웃 완료")
                st.rerun()

        if st.session_state.user_email:
            st.caption(f"현재 로그인: {st.session_state.user_email}")
        else:
            st.caption("현재 로그인: (없음)")

        st.markdown("### LLM 모델 선택")
        st.session_state.model_name = st.radio("모델", options=["gpt-4o-mini"], index=0, horizontal=False)

        st.markdown("### 세션 관리")
        if not st.session_state.access_token:
            st.info("로그인 후 세션 관리/저장 기능을 사용할 수 있습니다.")
        else:
            sb = get_supabase(st.session_state.access_token, st.session_state.refresh_token)
            sessions = fetch_sessions(sb)
            labels = ["— 선택 —"] + [f"{s.get('title', '제목 없음')} | {s['id']}" for s in sessions]
            sel = st.selectbox("저장된 세션", labels, key="session_pick")

            if sel != st.session_state.select_prev:
                st.session_state.select_prev = sel
                if sel != "— 선택 —":
                    sid = sel.split("|")[-1].strip()
                    st.session_state.session_id = sid
                    st.session_state.messages = load_messages(sb, sid)
                    st.session_state.pending_auto_title = False
                    st.session_state.needs_reply = False
                    st.rerun()

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if st.button("세션로드"):
                    if sel != "— 선택 —":
                        sid = sel.split("|")[-1].strip()
                        st.session_state.session_id = sid
                        st.session_state.messages = load_messages(sb, sid)
                        st.session_state.pending_auto_title = False
                        st.session_state.needs_reply = False
                        st.success("세션을 불러왔습니다.")
                    else:
                        st.warning("세션을 선택하세요.")

            with bcol2:
                if st.button("세션저장"):
                    msgs = st.session_state.messages
                    if len(msgs) < 2:
                        st.warning("저장할 대화(질문·답변)가 충분하지 않습니다.")
                    else:
                        u = next((m["content"] for m in msgs if m["role"] == "user"), "")
                        a = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                        title = generate_session_title(st.session_state.model_name, u, a)
                        new_id = clone_session_with_title(sb, st.session_state.session_id, msgs, title)
                        st.success(f"새 세션으로 저장했습니다: {title}")
                        st.session_state.session_id = new_id
                        st.session_state.pending_auto_title = False
                        st.session_state.needs_reply = False
                        st.rerun()

            if st.button("세션삭제"):
                if sel != "— 선택 —":
                    sid = sel.split("|")[-1].strip()
                    delete_session(sb, sid)
                    st.session_state.messages = []
                    st.session_state.session_id = str(uuid.uuid4())
                    st.session_state.pending_auto_title = True
                    st.session_state.needs_reply = False
                    st.session_state.select_prev = "— 선택 —"
                    st.success("삭제했습니다.")
                    st.rerun()
                else:
                    st.warning("삭제할 세션을 선택하세요.")

            if st.button("화면초기화"):
                st.session_state.messages = []
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.pending_auto_title = True
                st.session_state.needs_reply = False
                st.session_state.select_prev = "— 선택 —"
                st.rerun()

            if st.button("vectordb"):
                names = list_vector_file_names(sb, st.session_state.session_id)
                if names:
                    st.text("현재 세션 벡터에 포함된 파일:\n" + "\n".join(f"- {n}" for n in names))
                else:
                    st.text("현재 세션에 저장된 벡터 문서가 없습니다.")

            st.markdown("### PDF 업로드")
            files = st.file_uploader("PDF", type=["pdf"], accept_multiple_files=True)
            if st.button("파일 처리하기") and files:
                for f in files:
                    suffix = Path(f.name).suffix or ".pdf"
                    tmp = Path(__file__).resolve().parent / f"_tmp_{uuid.uuid4().hex}{suffix}"
                    tmp.write_bytes(f.getvalue())
                    try:
                        n = process_pdf_upload(sb, st.session_state.session_id, f.name, str(tmp))
                        ensure_session_row(sb, st.session_state.session_id, "임시 세션")
                        st.success(f"{f.name}: 청크 {n}개 저장")
                    except Exception as ex:
                        st.error(f"{f.name} 처리 실패: {ex}")
                        logging.exception("PDF 처리 오류")
                    finally:
                        tmp.unlink(missing_ok=True)
                try:
                    sync_messages(sb, st.session_state.session_id, st.session_state.messages)
                except Exception as ex:
                    logging.warning("자동 저장(메시지) 실패: %s", ex)

            st.markdown("### 현재 설정")
            st.text(
                f"모델: {st.session_state.model_name}\n"
                f"세션 ID: {st.session_state.session_id}\n"
                f"대화 메시지 수: {len(st.session_state.messages)}"
            )

    if not st.session_state.access_token:
        st.info("왼쪽 사이드바에서 Supabase 로그인 후 사용하세요.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        st.warning("OpenAI API Key를 입력하면 RAG 답변 생성이 가능합니다.")

    sb_main = get_supabase(st.session_state.access_token, st.session_state.refresh_token)

    # 메인 채팅
    for m in st.session_state.messages:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["content"])

    if st.session_state.needs_reply:
        user_q = ""
        for m in reversed(st.session_state.messages):
            if m["role"] == "user":
                user_q = m["content"]
                break

        ctx = ""
        if os.getenv("OPENAI_API_KEY"):
            ctx = build_rag_context(sb_main, st.session_state.session_id, user_q)

        system_prompt = (
            "당신은 문서 기반으로 답하는 도우미입니다. 다음 규칙을 따르세요.\n"
            "- 답변은 # ## ### 헤딩으로 구조화하고 존댓말을 사용합니다.\n"
            "- 구분선(---)과 취소선(~~)은 사용하지 마세요.\n"
            "- 참조·출처 문구는 넣지 마세요.\n"
        )
        if ctx:
            system_prompt += "\n참고 문서:\n" + ctx

        parts: list[str] = []

        def gen() -> Iterable[str]:
            if not os.getenv("OPENAI_API_KEY"):
                yield "OpenAI API Key가 필요합니다. 사이드바에서 입력 후 다시 질문해 주세요."
                return
            for piece in stream_answer(st.session_state.model_name, system_prompt, st.session_state.messages):
                parts.append(piece)
                yield piece

        with st.chat_message("assistant"):
            st.write_stream(gen)

        raw = "".join(parts)
        cleaned = remove_separators(raw) if raw else raw
        if cleaned and os.getenv("OPENAI_API_KEY"):
            extras = suggest_followups(st.session_state.model_name, user_q, cleaned)
            block = cleaned + "\n\n### 💡 다음에 물어볼 수 있는 질문들\n" + extras
        else:
            block = cleaned or "응답을 생성하지 못했습니다."

        st.session_state.messages.append({"role": "assistant", "content": block})
        st.session_state.needs_reply = False

        try:
            ensure_session_row(sb_main, st.session_state.session_id, "임시 세션")
            sync_messages(sb_main, st.session_state.session_id, st.session_state.messages)
            if st.session_state.pending_auto_title and len(st.session_state.messages) >= 2 and os.getenv("OPENAI_API_KEY"):
                u = next((x["content"] for x in st.session_state.messages if x["role"] == "user"), "")
                a = next((x["content"] for x in st.session_state.messages if x["role"] == "assistant"), "")
                t = generate_session_title(st.session_state.model_name, u, a)
                sb_main.table("chat_sessions").update({"title": t}).eq("id", st.session_state.session_id).execute()
                st.session_state.pending_auto_title = False
        except Exception as ex:
            logging.warning("자동 저장 실패: %s", ex)

        st.rerun()

    user_q = st.chat_input("질문을 입력하세요")
    if user_q:
        st.session_state.messages.append({"role": "user", "content": user_q})
        st.session_state.needs_reply = True
        st.rerun()


if __name__ == "__main__":
    main()

