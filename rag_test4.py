# -*- coding: utf-8 -*-
"""
교재 493~499쪽 rag_test4.py  (Deploying a local LLM & rag system using LangServe, example5)

rag_test3.py(Gemini 사용)에서
  - Google Gemini API key를 가져오는 부분을 삭제하고
  - 19라인 `from langserve import RemoteRunnable` 을 추가해서
LangServe 서버(로컬 PC의 Ollama 맞춤형 LLM)를 원격으로 호출하는 RAG 챗봇입니다.

추가 기능
  1) 대화 기억(히스토리): 교재 376~380쪽 "Streamlit_test2.py - 대화내용 기억하기" 방식 그대로
     MessagesPlaceholder + ChatMessageHistory + RunnableWithMessageHistory 와
     session_state["store"] 에 session_id 별 대화 기록을 저장하는 get_session_history 를 사용
  2) 대화 기록 저장/불러오기: 대화를 data/chat_history/*.json 에 저장하고
     사이드바에서 예전 대화를 다시 열거나 새 대화를 시작할 수 있음
  3) 사용자 정보: user_profile.json 의 이름/학번(+전화번호/주소)을 시스템 프롬프트에 넣어서
     "내가 누구지?" 라고 물으면 이름과 학번을 답함 (사이드바 '내 정보'에서 수정 가능)
  4) ngrok 도메인으로 챗봇 화면을 공개할 때: APP_PASSWORD 가 있으면 외부 접속자에게 비밀번호를 묻고,
     외부 접속자는 원격 LLM 주소를 바꿀 수 없음

교재 대비 변경점 (동작은 동일)
  - 최신 LangChain 패키지 구조에 맞게 import 경로 수정
  - 원격 LLM 주소를 코드에 하드코딩하지 않고 config.bat(LANGSERVE_URL) 또는 사이드바 입력에서 받음
  - 업로드 파일을 현재 폴더가 아니라 data/uploads 폴더에 저장
  - as_retriever(..., vervose=True) 오타 인자 제거 (최신 버전에서 오류 발생)
"""
import json
import os
import uuid
from datetime import datetime
from operator import itemgetter
from pathlib import Path

import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage
from langchain_ollama import ChatOllama  # 교재 6라인 (원격 LLM을 쓰므로 실제로는 사용하지 않음)

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable  # 교재 19라인: 원격에 존재하는 LLM을 구동시키는 모듈

# 교재 376쪽: 챗봇에 기억 기능을 추가하기 위한 모듈
from langchain_core.prompts import MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
HISTORY_DIR = DATA_DIR / "chat_history"
PROFILE_FILE = BASE_DIR / "user_profile.json"
DEFAULT_LANGSERVE_URL = "http://127.0.0.1:8000/llm/"
DEFAULT_PROFILE = {"name": "신동진", "student_id": "2670040", "phone": "", "address": ""}
# 전화번호/주소는 user_profile.json 에 없으면 Streamlit Secrets(또는 환경변수)의 USER_PHONE, USER_ADDRESS 를 사용
# -> 공개 GitHub 저장소에 개인정보를 올리지 않고 Cloud 앱에서만 쓸 수 있게
GREETING = "안녕하세요! 주어진 문서에 대해 궁금하신 것이 있으면 언제든 물어봐주세요!"
MAX_HISTORY_MESSAGES = 10  # LLM에 함께 보낼 최근 대화 수 (질문+답변 5쌍)


def get_langserve_url():
    """원격 LLM(LangServe) 주소: 환경변수 -> Streamlit secrets -> 기본값 순서로 찾는다."""
    url = os.environ.get("LANGSERVE_URL")
    if not url:
        try:
            url = st.secrets.get("LANGSERVE_URL")  # Streamlit Cloud 배포 시 Secrets에 등록
        except Exception:
            url = None
    return url or DEFAULT_LANGSERVE_URL


def get_setting(name, default=""):
    """환경변수(config.bat) -> Streamlit secrets -> 기본값"""
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except Exception:
            value = None
    return value or default


def is_local_request():
    """내 PC(localhost)에서 연 화면이면 True, ngrok 도메인 등 외부에서 들어온 접속이면 False"""
    try:
        host = (st.context.headers.get("Host") or "").lower()
    except Exception:
        return True
    host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    return host in ("", "localhost", "127.0.0.1", "[::1]", "::1")


def password_gate():
    """APP_PASSWORD 가 설정돼 있으면, 외부에서 들어온 사람에게만 비밀번호를 묻는다."""
    password = get_setting("APP_PASSWORD")
    if not password or is_local_request() or st.session_state.get("authed"):
        return
    st.info("외부 접속입니다. 비밀번호를 입력해 주세요.")
    entered = st.text_input("비밀번호", type="password")
    if entered:
        if entered == password:
            st.session_state["authed"] = True
            st.rerun()
        st.error("비밀번호가 다릅니다.")
    st.stop()


# ------------------------------------------------------------------
# 사용자 정보 (user_profile.json)
# ------------------------------------------------------------------
def load_profile():
    try:
        data = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
        profile = {
            "name": data.get("name", ""),
            "student_id": str(data.get("student_id", "")),
            "phone": str(data.get("phone", "")),
            "address": str(data.get("address", "")),
        }
    except Exception:
        profile = dict(DEFAULT_PROFILE)
    if not profile["phone"]:
        profile["phone"] = str(get_setting("USER_PHONE"))
    if not profile["address"]:
        profile["address"] = str(get_setting("USER_ADDRESS"))
    return profile


def save_profile(profile):
    try:
        PROFILE_FILE.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except Exception as e:  # Streamlit Cloud처럼 쓰기 금지인 곳에서는 이번 세션에만 적용
        logger.warning(f"user_profile.json 저장 실패: {e}")
        return False


AI_NAME = "동서울 안내 AI"


def build_system_prompt(profile):
    # ChatPromptTemplate 에서 { } 가 변수로 해석되지 않도록 이스케이프
    name = profile["name"].replace("{", "{{").replace("}", "}}")
    sid = profile["student_id"].replace("{", "{{").replace("}", "}}")
    phone = profile.get("phone", "").replace("{", "{{").replace("}", "}}")
    address = profile.get("address", "").replace("{", "{{").replace("}", "}}")
    extra = ""
    if phone:
        extra += f"\n- 전화번호: {phone}"
    if address:
        extra += f"\n- 주소: {address}"
    extra_rule = ""
    if phone or address:
        extra_rule = "\n- 사용자가 자신의 전화번호나 주소를 물으면 위 정보로 답하세요."
    return f"""당신의 이름은 '{AI_NAME}'이며, 동서울대학교 컴퓨터소프트웨어과 안내를 돕는 AI 어시스턴트입니다.
항상 한국어로, 1~3문장 이내로 답하세요.

[AI(당신) 정보]
- 이름: {AI_NAME}
- 당신은 사용자가 아닙니다. 사용자의 이름을 당신의 이름이라고 말하면 안 됩니다.

[사용자(지금 대화하는 사람) 정보]
- 이름: {name}
- 학번: {sid}{extra}
- 이 정보는 사용자가 자기 자신(나, 난, 내, 저, 제)에 대해 물을 때만 사용하세요. 그 밖의 질문에 사용자 이름을 답으로 쓰지 마세요.
- 사용자가 자신이 누구인지 물으면 이름과 학번을 둘 다 말하세요.{extra_rule}

[규칙]
- 이전 대화를 기억하고, '방금 질문', '이전 질문' 같은 말이 나오면 대화 기록에서 바로 앞의 질문과 답을 찾아 답하세요.
- 모르는 정보는 지어내지 말고 모른다고 답하세요.
- 뜻을 알 수 없는 입력이면 다시 말해 달라고 요청하세요. 사용자의 말을 그대로 따라 하지 마세요.
- 이전 대화에 틀린 답이 있었다면 따라 하지 말고 위 정보를 기준으로 바로잡으세요.

[예시]
사용자: 넌 누구야?
AI: 저는 {AI_NAME}입니다.
사용자: 난 누구야?
AI: {name}님이시고, 학번은 {sid}입니다.
사용자: what is your name?
AI: 제 이름은 {AI_NAME}입니다.
(직전 질문이 '1+1은?'이고 답이 '2입니다.'였을 때)
사용자: 이전 질문에 대한 답이 뭐였지?
AI: 직전 질문 '1+1은?'의 답은 '2입니다.'였습니다.
사용자: ㅁㄴㅇㄹㅁㄴㅇ
AI: 무슨 뜻인지 잘 모르겠어요. 다시 말씀해 주시겠어요?"""


# ------------------------------------------------------------------
# 대화 기록 저장/불러오기 (data/chat_history/<session_id>.json)
# ------------------------------------------------------------------
def new_session_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]


def history_path(session_id):
    return HISTORY_DIR / f"{session_id}.json"


def load_conversation(session_id):
    try:
        return json.loads(history_path(session_id).read_text(encoding="utf-8"))
    except Exception:
        return None


def save_conversation(session_id, messages):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    old = load_conversation(session_id) or {}
    first_user = next((m.content for m in messages if m.role == "user"), "새 대화")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    data = {
        "id": session_id,
        "title": first_user[:30],
        "created": old.get("created", now),
        "updated": now,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }
    history_path(session_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def list_conversations():
    if not HISTORY_DIR.exists():
        return []
    convs = []
    for p in HISTORY_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            convs.append(d)
        except Exception:
            continue
    return sorted(convs, key=lambda d: d.get("updated", ""), reverse=True)


def delete_conversation(session_id):
    try:
        history_path(session_id).unlink()
    except FileNotFoundError:
        pass
    st.session_state["store"].pop(session_id, None)


# 교재 377쪽 30~33라인: session_id 별 ChatMessageHistory 를 session_state["store"] 에 저장/반환
def get_session_history(session_ids: str) -> BaseChatMessageHistory:
    if session_ids not in st.session_state["store"]:
        history = ChatMessageHistory()
        # 저장된 대화를 다시 연 경우, 파일 내용으로 기억을 복원
        saved = load_conversation(session_ids)
        if saved:
            for m in saved["messages"]:
                if m["role"] == "user":
                    history.add_user_message(m["content"])
                else:
                    history.add_ai_message(m["content"])
        st.session_state["store"][session_ids] = history
    return st.session_state["store"][session_ids]


def open_conversation(session_id):
    saved = load_conversation(session_id)
    st.session_state["session_id"] = session_id
    st.session_state["messages"] = [
        ChatMessage(role=m["role"], content=m["content"]) for m in (saved or {}).get("messages", [])
    ]


def start_new_conversation():
    st.session_state["session_id"] = new_session_id()
    st.session_state["messages"] = []


# ------------------------------------------------------------------
# 문서 처리 (교재 21~65라인)
# ------------------------------------------------------------------
def tiktoken_len(text):
    # 텍스트를 cl100k_base 인코딩으로 토큰화해서 토큰 개수를 반환 (chunk를 토큰 수 기준으로 나누기 위함)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def get_text(docs):

    doc_list = []
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    for doc in docs:
        file_name = str(UPLOAD_DIR / doc.name)  # doc 객체의 이름을 파일 이름으로 사용
        with open(file_name, "wb") as file:  # 파일을 doc.name으로 저장
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if ".pdf" in doc.name.lower():
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif ".docx" in doc.name.lower():
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        else:
            continue

        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    chunks = text_splitter.split_documents(text)
    return chunks


@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중...")
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(text_chunks):
    embeddings = load_embeddings()

    vectordb = FAISS.from_documents(text_chunks, embeddings)

    return vectordb


def main():

    global retriever

    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:")

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    password_gate()

    # 채팅 대화기록을 점검 (교재 81~82라인): session_id 별 ChatMessageHistory 저장소
    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    if "session_id" not in st.session_state:
        start_new_conversation()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "profile" not in st.session_state:
        st.session_state["profile"] = load_profile()

    def print_history():
        if not st.session_state.messages:
            st.chat_message("assistant").write(GREETING)
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    with st.sidebar:
        uploaded_files = st.file_uploader("Upload your file", type=['pdf', 'docx'], accept_multiple_files=True)
        process = st.button("Process")
        # ---------- 교재에 없는 추가 기능 (기본은 접혀 있음) ----------
        st.divider()
        with st.expander("⚙️ 추가 기능", expanded=False):
            if st.session_state.processComplete:
                st.success("문서 처리 완료 - RAG 모드로 답변합니다.")
            else:
                st.info("문서를 올리고 Process를 누르면 RAG 모드, 아니면 일반 대화 모드입니다.")

            # 대화 기록
            st.markdown("**💬 대화 기록**")
            col1, col2 = st.columns(2)
            if col1.button("➕ 새 대화", use_container_width=True):
                start_new_conversation()
                st.rerun()
            if col2.button("🗑 현재 대화 삭제", use_container_width=True):
                delete_conversation(st.session_state["session_id"])
                start_new_conversation()
                st.rerun()

            conversations = list_conversations()
            if not conversations:
                st.caption("저장된 대화가 없습니다.")
            for conv in conversations[:30]:
                is_current = conv["id"] == st.session_state["session_id"]
                label = f"{'▶ ' if is_current else ''}{conv['title']}  ·  {conv['updated'][5:]}"
                if st.button(label, key=f"conv_{conv['id']}", use_container_width=True,
                             type="primary" if is_current else "secondary"):
                    open_conversation(conv["id"])
                    st.rerun()

            # 내 정보
            st.divider()
            profile = st.session_state["profile"]
            st.markdown(f"**🙋 내 정보** : {profile['name']} ({profile['student_id']})")
            name = st.text_input("이름", value=profile["name"])
            student_id = st.text_input("학번", value=profile["student_id"])
            phone = st.text_input("전화번호", value=profile.get("phone", ""))
            address = st.text_input("주소", value=profile.get("address", ""))
            if st.button("내 정보 저장", key="save_profile"):
                st.session_state["profile"] = {"name": name.strip(), "student_id": student_id.strip(),
                                               "phone": phone.strip(), "address": address.strip()}
                save_profile(st.session_state["profile"])
                st.rerun()

            # 원격 LLM 주소
            st.divider()
            if is_local_request():
                langserve_url = st.text_input("원격 LLM(LangServe) 주소", value=get_langserve_url(),
                                              help="로컬: http://127.0.0.1:8000/llm/  /  ngrok: https://<도메인>/llm/")
            else:
                # 외부 방문자가 서버가 접속할 주소를 마음대로 바꾸지 못하도록 고정
                langserve_url = get_langserve_url()
                st.caption("원격 LLM 주소는 서버 PC에서만 바꿀 수 있어요.")

    if process:
        if not uploaded_files:
            st.sidebar.warning("먼저 PDF 또는 DOCX 파일을 올려주세요.")
        else:
            with st.spinner("문서를 읽고 벡터 DB를 만드는 중..."):
                files_text = get_text(uploaded_files)
                text_chunks = get_text_chunks(files_text)
                vectorstore = get_vectorstore(text_chunks)
                retriever = vectorstore.as_retriever(search_type='mmr')
                st.session_state['retriever'] = retriever

                st.session_state.processComplete = True
            st.rerun()

    def format_docs(docs):
        # 검색한 문서 결과를 하나의 문단으로 합쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)

    SYSTEM_PROMPT = build_system_prompt(st.session_state["profile"])

    RAG_PROMPT_TEMPLATE = """검색된 문맥을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
문서에 관한 질문인데 문맥에 답이 없으면 모른다고 답변하세요.
인사, 사용자 본인, 당신(AI), 이전 대화에 관한 질문은 문맥 없이 시스템 정보와 대화 기록으로 답하세요.
Question: {question}
Context: {context}
Answer:"""

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요"):
        # 사용자가 입력한 내용
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):

            # ngrok 무료 도메인의 브라우저 경고 페이지를 건너뛰기 위한 헤더 (로컬 주소에서는 영향 없음)
            llm = RemoteRunnable(langserve_url, headers={"ngrok-skip-browser-warning": "true"})
            chat_container = st.empty()
            success = False

            try:
                if st.session_state.processComplete == True:
                    # 시스템(사용자 정보) + 이전 대화(history) + RAG 질문
                    prompt1 = ChatPromptTemplate.from_messages([
                        ("system", SYSTEM_PROMPT),
                        MessagesPlaceholder(variable_name="history", n_messages=MAX_HISTORY_MESSAGES),
                        ("human", RAG_PROMPT_TEMPLATE),
                    ])

                    retriever = st.session_state['retriever']
                    # 체인을 생성합니다.
                    rag_chain = (
                        RunnablePassthrough.assign(
                            context=itemgetter("question") | retriever | format_docs,
                        )
                        | prompt1
                        | llm
                        | StrOutputParser()
                    )
                    chain = rag_chain

                else:
                    prompt2 = ChatPromptTemplate.from_messages([
                        ("system", SYSTEM_PROMPT),
                        MessagesPlaceholder(variable_name="history", n_messages=MAX_HISTORY_MESSAGES),
                        ("human", "{question}"),
                    ])

                    # 체인을 생성합니다.
                    chain = prompt2 | llm | StrOutputParser()

                # 교재 378쪽 59~66라인: 질문과 이전 대화 history 를 연결하는 chain_with_memory
                chain_with_memory = RunnableWithMessageHistory(
                    chain,
                    get_session_history,
                    input_messages_key="question",
                    history_messages_key="history",
                )

                # 교재 379쪽 68~71라인: session_id 별로 대화가 저장/연결된다
                answer = chain_with_memory.stream(
                    {"question": user_input},
                    config={"configurable": {"session_id": st.session_state["session_id"]}},
                )
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("assistant", "".join(chunks))
                save_conversation(st.session_state["session_id"], st.session_state.messages)
                success = True

            except Exception as e:
                logger.exception(e)
                st.session_state.messages.pop()  # 실패한 질문은 기록에서 제외
                chat_container.error(
                    f"원격 LLM({langserve_url})에 연결하지 못했습니다.\n\n"
                    "Ollama 창과 LangServe 창이 켜져 있는지 확인해 주세요.\n\n"
                    f"오류: {e}"
                )
        if success:
            st.rerun()  # 사이드바 대화 목록 갱신


if __name__ == '__main__':
    main()
