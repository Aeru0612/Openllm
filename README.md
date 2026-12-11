# Streamlit Cloud 배포용 (교재 501~505쪽)

이 폴더의 `rag_test4.py`, `requirements.txt` 를 GitHub 저장소에 올리고 https://share.streamlit.io 에서 배포하세요.

앱 설정 → **Secrets** 에 LangServe 주소(ngrok 고정 도메인)를 넣어야 해요.

```
LANGSERVE_URL = "https://내도메인.ngrok-free.app/llm/"
```

클라우드 앱이 답변하려면 내 PC에서 Ollama, LangServe, ngrok이 켜져 있어야 해요 (`start_all.bat`).

참고: Streamlit Cloud에서는 앱이 재시작되면 저장한 대화 기록(`data/chat_history`)과 '내 정보' 수정 내용이 사라질 수 있어요.
이름·학번 기본값을 바꾸려면 `user_profile.json` 을 같이 올리세요.

## 전화번호·주소 (선택)
개인정보를 공개 저장소에 올리지 않도록, 전화번호와 주소는 Streamlit 앱 설정 → **Secrets** 에 넣어요.

```
USER_PHONE = "010-0000-0000"
USER_ADDRESS = "주소"
```

`user_profile.json` 에 `phone`, `address` 를 직접 넣어도 되지만 그러면 GitHub에 공개돼요.
