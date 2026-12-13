"""Private save round-trips and real Streamlit question navigation."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import homework_progress as saves


def test_private_save_roundtrip_and_delete(tmp_path):
    first, second = saves.new_code(), saves.new_code()
    data = {"assignment": "hw_1", "question": 2,
            "conversations": {"q2": {"display": [{"role": "user", "content": "שלום"}]}},
            "completed": {"hw_1:pdf": [1]}}
    saves.write_progress(first, data, tmp_path)
    assert saves.read_progress(first, tmp_path) == data
    assert saves.save_path(first, tmp_path).stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileNotFoundError):
        saves.read_progress(second, tmp_path)
    data["question"] = 3
    saves.write_progress(first, data, tmp_path)
    assert saves.read_progress(first, tmp_path)["question"] == 3
    saves.delete_progress(first, tmp_path)
    assert not saves.save_path(first, tmp_path).exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_or_corrupt_save(tmp_path):
    with pytest.raises(ValueError):
        saves.read_progress("../../private", tmp_path)
    code = saves.new_code()
    for invalid in ['{"version": 2}', '[]', '{"version": 1, "progress": {"conversations": {"q": {"history": [42]}}}}']:
        saves.save_path(code, tmp_path).write_text(invalid)
        with pytest.raises(ValueError):
            saves.read_progress(code, tmp_path)


def test_configured_directory_and_portable_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOMEWORK_PROGRESS_DIR", str(tmp_path))
    monkeypatch.delenv("HOMEWORK_PROGRESS_DATABASE_URL", raising=False)
    code = saves.new_code()
    data = {"assignment": "HW1", "question": 2, "completed": {}, "conversations": {}}
    saves.write_progress(code, data)
    assert saves.save_path(code).parent == tmp_path
    backup = saves.encode_progress(saves.read_progress(code))
    saves.delete_progress(code)
    assert not saves.save_path(code).exists()
    assert saves.decode_progress(backup.encode("utf-8")) == data


def test_changed_material_invalidates_chat():
    original = saves.context_id("hw_1", 1, "pdf", ["BFS"])
    for args in [("hw_1", 2, "pdf", ["BFS"]), ("hw_2", 1, "pdf", ["BFS"]),
                 ("hw_1", 1, "new-pdf", ["BFS"]), ("hw_1", 1, "pdf", ["DFS"])]:
        assert saves.context_id(*args) != original


@pytest.fixture
def homework_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import rag_engine as rag
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("UI_LANGUAGE", "en")
    monkeypatch.setattr(rag, "HybridRetriever", lambda: SimpleNamespace(chunks={}))
    # Save all UI-test progress outside the real user's progress directory.
    monkeypatch.setattr(saves, "write_progress", lambda code, data: _write(code, data, tmp_path))
    monkeypatch.setattr(saves, "read_progress", lambda code: _read(code, tmp_path))
    monkeypatch.setattr(saves, "delete_progress", lambda code: _delete(code, tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    app.radio(key="study_mode").set_value("homework").run()
    assert not app.exception
    return app, tmp_path


_write, _read, _delete = saves.write_progress, saves.read_progress, saves.delete_progress


def test_question_navigation_and_no_homework_chips(homework_app):
    from langchain_core.messages import HumanMessage, AIMessage
    app, _ = homework_app
    assert app.radio(key="hw_question").value == 1
    assert "Question 1" in app.subheader[0].value
    assert not any(str(b.key).startswith("chip") for b in app.button)
    app.session_state.display = [{"role": "user", "content": "My reasoning", "rtl": False}]
    app.session_state.history = [HumanMessage("My reasoning"), AIMessage("Try an invariant")]
    app.radio(key="hw_question").set_value(2).run()
    assert not app.exception
    assert app.session_state.display == []
    assert "Question 2" in app.subheader[0].value
    assert app.session_state.active_homework_problems == [2]
    app.radio(key="hw_question").set_value(1).run()
    assert app.session_state.display[0]["content"] == "My reasoning"
    assert app.session_state.history[1].content == "Try an invariant"
    assert not app.exception


def test_accounts_hash_passwords_and_encrypt_api_keys(tmp_path):
    import user_store
    secret = user_store.create_account("Dana_1", "secret123", tmp_path)
    raw = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "secret123" not in raw
    progress = {"assignment": "hw_1", "question": 2, "completed": {"hw_1:x": [2]},
                "conversations": {"c1": {"display": [{"role": "user", "content": "שלום"}],
                                         "history": [{"role": "user", "content": "שלום"}]}}}
    user_store.save("dana_1", secret, progress, {"openai_key": "sk-123", "other": "x"},
                    {"remember_api_keys": True}, tmp_path)
    raw = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "sk-123" not in raw  # encrypted with a key derived from the password
    # Usernames ignore letter case; the right password unlocks everything.
    again = user_store.sign_in("DANA_1", "secret123", tmp_path)
    loaded, keys, settings = user_store.load("dana_1", again, tmp_path)
    assert loaded["question"] == 2 and loaded["completed"] == {"hw_1:x": [2]}
    assert loaded["conversations"]["c1"]["display"][0]["content"] == "שלום"
    assert keys == {"openai_key": "sk-123"}
    assert settings == {"remember_api_keys": True}


def test_account_errors(tmp_path):
    import user_store
    user_store.create_account("dana", "secret123", tmp_path)
    for call, args, reason in [
        (user_store.create_account, ("dana", "other123"), "taken"),
        (user_store.create_account, ("x", "secret123"), "bad_username"),
        (user_store.create_account, ("noa", "123"), "short_password"),
        (user_store.sign_in, ("dana", "wrong-password"), "wrong_login"),
        (user_store.sign_in, ("nobody", "secret123"), "wrong_login"),
    ]:
        with pytest.raises(user_store.AccountError, match=reason):
            call(*args, tmp_path)


def test_damaged_saved_data_is_reset_not_fatal(tmp_path):
    import json
    import user_store
    secret = user_store.create_account("dana", "secret123", tmp_path)
    path = next(tmp_path.glob("*.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(progress={"question": "two"}, api_keys="not-encrypted")
    path.write_text(json.dumps(record), encoding="utf-8")
    assert user_store.load("dana", secret, tmp_path) == (
        {"conversations": {}, "completed": {}}, {}, {"remember_api_keys": True})


def _account_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import rag_engine as rag
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("UI_LANGUAGE", "en")
    monkeypatch.setenv("TUTOR_USER_DIR", str(tmp_path))
    monkeypatch.delenv("TUTOR_DATABASE_URL", raising=False)
    monkeypatch.delenv("HOMEWORK_PROGRESS_DATABASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(rag, "HybridRetriever", lambda: SimpleNamespace(chunks={}))
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()


def _sign(app, name, password, button):
    app.text_input(key="login_name").set_value(name)
    app.text_input(key="login_password").set_value(password)
    app.button(key=button).click().run()
    assert not app.exception


def test_chat_homework_progress_and_key_come_back_after_signing_in(monkeypatch, tmp_path):
    """No resume codes: signing in on a new visit restores everything."""
    app = _account_app(monkeypatch, tmp_path)
    _sign(app, "dana", "secret123", "sign_up")
    assert app.session_state.account[0] == "dana"
    app.radio(key="study_mode").set_value("homework").run()
    app.radio(key="hw_question").set_value(2).run()
    app.checkbox[0].check().run()
    app.session_state.display = [{"role": "user", "content": "Saved question", "rtl": False}]
    app.text_input(key="openai_key").set_value("sk-remembered").run()
    assert not app.exception

    fresh = _account_app(monkeypatch, tmp_path)
    assert fresh.session_state.display == []
    _sign(fresh, "dana", "secret123", "sign_in")
    assert fresh.radio(key="study_mode").value == "homework"
    assert fresh.radio(key="hw_question").value == 2
    assert fresh.checkbox[0].value
    assert fresh.session_state.display[0]["content"] == "Saved question"
    assert fresh.text_input(key="openai_key").value == "sk-remembered"
    # No resume code or backup controls are shown any more.
    assert not any("Resume" in t.label for t in fresh.text_input)
    assert not any(b.label in ("Resume", "Restore backup") for b in fresh.button)

    # Turning "remember" off removes the key from the account.
    fresh.toggle(key="remember_api_keys").set_value(False).run()
    third = _account_app(monkeypatch, tmp_path)
    _sign(third, "dana", "secret123", "sign_in")
    assert third.text_input(key="openai_key").value == ""
    assert third.session_state.display[0]["content"] == "Saved question"


def test_wrong_password_shows_error_and_sign_out_clears_the_session(monkeypatch, tmp_path):
    app = _account_app(monkeypatch, tmp_path)
    _sign(app, "dana", "secret123", "sign_up")
    app.session_state.display = [{"role": "user", "content": "Private chat", "rtl": False}]
    app.run()
    app.button(key="sign_out").click().run()
    assert not app.exception
    assert "account" not in app.session_state
    assert app.session_state.display == []
    _sign(app, "dana", "nope-nope", "sign_in")
    assert any("Wrong username or password" in e.value for e in app.error)
    assert app.session_state.display == []


def test_delete_all_saved_chats(monkeypatch, tmp_path):
    import user_store
    app = _account_app(monkeypatch, tmp_path)
    _sign(app, "dana", "secret123", "sign_up")
    app.session_state.display = [{"role": "user", "content": "Old chat", "rtl": False}]
    app.run()
    next(b for b in app.button if b.label == "Delete all saved chats").click().run()
    assert not app.exception
    assert app.session_state.display == []
    secret = user_store.sign_in("dana", "secret123", tmp_path)
    assert "Old chat" not in str(user_store.load("dana", secret, tmp_path)[0])


def test_generic_help_uses_sidebar_problem(homework_app, monkeypatch):
    import rag_engine as rag
    from homework_material import problem_numbers
    app, _ = homework_app
    observed = []
    monkeypatch.setattr(rag, "get_llm", lambda **kwargs: object())

    def prepare(question, week, retriever, homework, **kwargs):
        observed.append((question, homework))
        return rag.RetrievalDecision("insufficient", normalized_question=question)

    monkeypatch.setattr(rag, "prepare_retrieval", prepare)
    app.radio(key="hw_question").set_value(3).run()
    app.chat_input[0].set_value("Can you give me a hint?").run()
    assert not app.exception
    assert len(observed) == 1
    assert problem_numbers(observed[0][0]) == {3}
    assert [p["number"] for p in observed[0][1]["problem_statements"]] == [3]
    assert len(app.session_state.display) == 2
    app.radio(key="hw_question").set_value(2).run()
    assert app.session_state.display == []


def test_model_reply_math_is_normalized_in_live_and_saved_chat(homework_app, monkeypatch):
    import rag_engine as rag
    app, _ = homework_app
    monkeypatch.setattr(rag, "get_llm", lambda **kwargs: object())
    monkeypatch.setattr(rag, "prepare_retrieval", lambda question, *args, **kwargs:
                        rag.RetrievalDecision("answer", normalized_question=question, assignment_count=1))
    reply = r'Consider \(T(n)=n^2\). Then \[\sum_{i=1}^{n}i=\frac{n(n+1)}{2}\] (Assignment 1)'
    monkeypatch.setattr(rag, "generate_scoped_answer", lambda *args, **kwargs: reply)
    app.chat_input[0].set_value("Give me a hint").run()
    assert not app.exception
    expected = 'Consider $T(n)=n^2$.'
    assert any(expected in m.value and '$$' in m.value for m in app.markdown)
    app.radio(key="hw_question").set_value(2).run()
    app.radio(key="hw_question").set_value(1).run()
    assert any(expected in m.value and '$$' in m.value for m in app.markdown)
    assert not app.exception
    assert app.get("image")  # Original PDF question image remains visible above chat.


def test_hebrew_saved_response_uses_latex(homework_app):
    app, _ = homework_app
    app.session_state.display = [{"role": "assistant", "content": r'זמן הריצה הוא \(O(n \log n)\)', "rtl": True}]
    app.run()
    assert not app.exception
    assert any(r'$O(n \log n)$' in m.value for m in app.markdown)


def test_original_page_button_and_no_extracted_text(homework_app):
    app, _ = homework_app
    app.radio(key="hw_question").set_value(5).run()
    assert not app.exception
    assert app.button(key="toggle_original_pages").label == "Show original pages"
    assert not any("Extracted text" in e.label for e in app.expander)
    compact = str(app.get("image")[0].proto)
    app.button(key="toggle_original_pages").click().run()
    assert not app.exception
    assert app.button(key="toggle_original_pages").label == "Show question only"
    assert str(app.get("image")[0].proto) != compact
    app.button(key="toggle_original_pages").click().run()
    assert not app.exception
    assert str(app.get("image")[0].proto) == compact


def test_answer_body_citations_expand_without_changing_history(homework_app, monkeypatch):
    import rag_engine as rag
    app, _ = homework_app
    chunk = rag.Chunk('test::0', 'Evidence', 1, 'tutorial_1',
                     'Tutorial 1 — Introduction to Algorithm Design and Analysis › Growth Rates — PDF pages 4–5')
    hit = rag.Hit(chunk, 0.9, 0.9)
    monkeypatch.setattr(rag, 'get_llm', lambda **kwargs: object())
    monkeypatch.setattr(rag, 'prepare_retrieval', lambda question, *args, **kwargs:
                        rag.RetrievalDecision('answer', [hit], normalized_question=question, assignment_count=1))
    monkeypatch.setattr(rag, 'generate_scoped_answer', lambda *args, **kwargs:
                        'Use the definition (Source 1). Consider the statement (Assignment 1).')
    app.chat_input[0].set_value('Give me a hint').run()
    assert not app.exception
    responses = [m.value for m in app.markdown if 'Use the definition' in m.value]
    assert responses and 'Tutorial 1 — pages 4–5' in responses[-1]
    assert 'Introduction to Algorithm Design and Analysis' not in responses[-1]
    assert 'pages 4–5' in responses[-1]
    assert 'Homework 1 — pages 1' in responses[-1]
    assert '(Source 1)' not in responses[-1]
    assert '(Source 1)' in app.session_state.history[-1].content
    app.radio(key='hw_question').set_value(2).run()
    app.radio(key='hw_question').set_value(1).run()
    assert not app.exception
    assert any('Use the definition' in m.value and 'Tutorial 1 — pages 4–5' in m.value for m in app.markdown)


def test_learn_chat_is_restored_on_sign_in_not_overwritten_by_empty_guest_chat(monkeypatch, tmp_path):
    app = _account_app(monkeypatch, tmp_path)
    _sign(app, "noa", "secret123", "sign_up")
    app.run()
    app.session_state.display = [{"role": "user", "content": "Learn chat", "rtl": False}]
    app.run()
    fresh = _account_app(monkeypatch, tmp_path)  # a guest page with an empty chat
    _sign(fresh, "noa", "secret123", "sign_in")
    assert fresh.session_state.display[0]["content"] == "Learn chat"
