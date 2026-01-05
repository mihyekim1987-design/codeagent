import streamlit as st
from streamlit_ace import st_ace
import subprocess
import os
import requests
import json
import re
import google.generativeai as genai # Gemini API 임포트

# --- Helper function to extract code from markdown ---
def extract_code_from_markdown(markdown_text):
    """Extracts the first code block from a markdown string."""
    match = re.search(r"```(?:[a-zA-Z0-9_+\-.#]*)\n(.*?)\n```", markdown_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

# --- Helper function to extract file creation info from markdown ---
def extract_file_creation_proposals(markdown_text):
    """
    Extracts all file creation proposals from a markdown string.
    Returns a list of dictionaries, each with "filename" and "content".
    Expected format for each proposal:
    CREATE_FILE: path/to/filename.ext
    ```python
    code content
    ```
    """
    proposals = []
    for match in re.finditer(r"CREATE_FILE:\s*(.+?)\n```(?:[a-zA-Z0-9_+\-.#]*)\n(.*?)\n```", markdown_text, re.DOTALL | re.IGNORECASE):
        filename = match.group(1).strip()
        filename = filename.strip('*') 
        code_content = match.group(2).strip()
        if filename and code_content: 
            proposals.append({"filename": filename, "content": code_content})
    return proposals

# --- Available Ollama Models ---
AVAILABLE_MODELS = [
    'qwen3:1.7b', 'qwen3:4b', 'qwen3:0.6b', 'qwen3:14b', 'qwen3:latest', # Ollama
    'gemini-1.5-pro-latest', 
    'gemini-1.5-flash-latest',
    'gemini-2.5-pro-preview-05-06', 
    'gemini-2.5-flash-preview-05-20'  
]

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Code Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Ollama and Model Configuration ---
def get_ai_response(prompt, chat_placeholder):
    """
    Sends a prompt to the selected AI model via Ollama or Gemini API and streams the response.
    A placeholder is used to update the chat UI incrementally.
    """
    print(f"[DEBUG] In get_ai_response, attempting to use model: '{st.session_state.selected_model}'")
    selected_model = st.session_state.selected_model
    full_response = ""

    try:
        if selected_model.startswith("gemini-"):
            gemini_api_key = st.session_state.get("gemini_api_key")
            if not gemini_api_key:
                chat_placeholder.error("Gemini API 키를 사이드바에서 입력해주세요.")
                return "Gemini API 키가 필요합니다."
            genai.configure(api_key=gemini_api_key)
            model = genai.GenerativeModel(selected_model)
            
            content_to_send = [prompt] # 텍스트 프롬프트만 사용
            
            chat_placeholder.info(f"AI가 생각 중입니다... 🤔 ({selected_model})")
            response_stream = model.generate_content(content_to_send, stream=True) # content_to_send에 이미지가 없음
            
            first_chunk = True
            for chunk in response_stream:
                if first_chunk:
                    chat_placeholder.empty()
                    first_chunk = False
                if chunk.text:
                    full_response += chunk.text
                    chat_placeholder.markdown(full_response + "▌")
            chat_placeholder.markdown(full_response)
            
            return full_response

        else: # Ollama
            ollama_api_url = "http://localhost:11434/api/generate"
            payload = {"model": selected_model, "prompt": prompt, "stream": True}
            chat_placeholder.info(f"AI가 생각 중입니다... 🤔 ({selected_model})")
            with requests.post(ollama_api_url, json=payload, stream=True) as response:
                response.raise_for_status()
                first_chunk = True
                for res_chunk in response.iter_lines():
                    if res_chunk:
                        if first_chunk:
                            chat_placeholder.empty()
                            first_chunk = False
                        try:
                            decoded_chunk = res_chunk.decode('utf-8')
                            json_part = json.loads(decoded_chunk)
                            response_piece = json_part.get("response", "")
                            full_response += response_piece
                            chat_placeholder.markdown(full_response + "▌")
                            if json_part.get("done"):
                                break
                        except json.JSONDecodeError:
                            print(f"Skipping non-JSON line from Ollama: {res_chunk}")
                            continue
            chat_placeholder.markdown(full_response)
            return full_response

    except requests.exceptions.ConnectionError as e:
        error_message = f"Ollama 서버에 연결할 수 없습니다 ({selected_model}): {e}. Ollama가 실행 중인지 확인하세요."
        chat_placeholder.error(error_message)
        return error_message
    except Exception as e: # Catching broader exceptions for Gemini and other issues
        error_message = f"AI 응답을 가져오는 중 오류 발생 ({selected_model}): {e}"
        if hasattr(e, 'response') and hasattr(e.response, 'text'): # For requests.HTTPError
             error_detail = e.response.text
             try:
                 parsed_error = json.loads(error_detail)
                 if "error" in parsed_error: error_detail = parsed_error["error"]
             except json.JSONDecodeError: pass
             error_message = f"API 요청 중 오류 ({selected_model}): {getattr(e.response, 'status_code', 'N/A')} - {error_detail}"

        chat_placeholder.error(error_message)
        return error_message


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "안녕하세요! 무엇을 도와드릴까요? 코드에 대해 질문하거나, 코드 생성을 요청하세요."}]
if "current_file" not in st.session_state:
    st.session_state.current_file = None
if "file_content" not in st.session_state:
    st.session_state.file_content = ""
if "current_path" not in st.session_state:
    st.session_state.current_path = os.getcwd()
if "selected_model" not in st.session_state:
    st.session_state.selected_model = AVAILABLE_MODELS[0] if AVAILABLE_MODELS else None
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = ""
if "sidebar_message" not in st.session_state: 
    st.session_state.sidebar_message = None
if "pending_actions_queue" not in st.session_state: 
    st.session_state.pending_actions_queue = []
if "actionable_proposals_from_last_response" not in st.session_state: 
    st.session_state.actionable_proposals_from_last_response = None
if "pre_approval_decision" not in st.session_state: 
    st.session_state.pre_approval_decision = None


# --- UI Styling (Placeholder - Can be expanded with CSS) ---
st.markdown("""
<style>
    /* Add custom CSS for a brighter, VS Code/Cursor-like theme */
    .stApp {
        /* background-color: #f0f2f6; /* Light gray background */
    }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        /* background-color: #ffffff; */
        /* color: #262730; */
    }
    /* Add more styles for chat, editor, etc. */
</style>
""", unsafe_allow_html=True)

# --- Sidebar Callbacks (복원) ---
def handle_new_folder_submission():
    folder_name = st.session_state.get("new_folder_input_key", "").strip()
    if not folder_name:
        st.session_state.sidebar_message = {"type": "warning", "text": "폴더 이름을 입력하세요."}
        return 
    try:
        new_folder_path = os.path.join(st.session_state.current_path, folder_name)
        os.makedirs(new_folder_path, exist_ok=True) 
        st.session_state.sidebar_message = {"type": "success", "text": f"폴더 '{folder_name}'이(가) 성공적으로 생성/확인되었습니다."}
    except Exception as e:
        st.session_state.sidebar_message = {"type": "error", "text": f"폴더 '{folder_name}' 생성 중 오류 발생: {e}"}
    finally:
        st.session_state.new_folder_input_key = "" 

def handle_new_file_submission():
    file_name = st.session_state.get("new_file_input_key", "").strip()
    if not file_name:
        st.session_state.sidebar_message = {"type": "warning", "text": "파일 이름을 입력하세요."}
        return
    try:
        new_file_path = os.path.join(st.session_state.current_path, file_name)
        if not os.path.exists(new_file_path):
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write("") 
            st.session_state.sidebar_message = {"type": "success", "text": f"파일 '{file_name}' 생성 완료!"}
            st.session_state.current_file = new_file_path
            st.session_state.file_content = "" 
        else:
            st.session_state.sidebar_message = {"type": "info", "text": f"파일 '{file_name}'이(가) 이미 존재하여 불러옵니다."}
            st.session_state.current_file = new_file_path
            try:
                with open(new_file_path, "r", encoding="utf-8") as f:
                    st.session_state.file_content = f.read()
            except Exception as e:
                 st.session_state.sidebar_message = {"type": "error", "text": f"파일 '{file_name}'을(를) 읽는 중 오류: {e}"}
                 st.session_state.file_content = "" 
    except Exception as e:
        st.session_state.sidebar_message = {"type": "error", "text": f"파일 '{file_name}' 처리 중 오류 발생: {e}"}
    finally:
        st.session_state.new_file_input_key = ""

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ 설정")
    st.text_input( 
        "Gemini API Key:",
        type="password",
        key="gemini_api_key",
        placeholder="Gemini API 키를 입력하세요."
    )
    st.markdown("---")

    st.header("📁 파일 탐색기")
    if st.session_state.get("sidebar_message"):
        msg = st.session_state.sidebar_message
        if msg["type"] == "success": st.success(msg["text"])
        elif msg["type"] == "warning": st.warning(msg["text"])
        elif msg["type"] == "error": st.error(msg["text"])
        elif msg["type"] == "info": st.info(msg["text"])
        st.session_state.sidebar_message = None

    st.text_input("새 폴더 이름", key="new_folder_input_key", on_change=handle_new_folder_submission, placeholder="새 폴더명 입력 후 Enter")
    st.text_input("새 파일 이름", key="new_file_input_key", on_change=handle_new_file_submission, placeholder="새 파일명 입력 후 Enter")

    if st.button("맨 위로 이동"):
        st.session_state.current_path = os.path.dirname(st.session_state.current_path)
        st.rerun()

    try:
        items = os.listdir(st.session_state.current_path)
        dirs = sorted([item for item in items if os.path.isdir(os.path.join(st.session_state.current_path, item))])
        files = sorted([item for item in items if os.path.isfile(os.path.join(st.session_state.current_path, item))])
        st.write(f"현재 경로: `{st.session_state.current_path}`")
        for d_name in dirs:
            if st.button(f"📄 {d_name}/", key=f"dir_{d_name}"):
                st.session_state.current_path = os.path.join(st.session_state.current_path, d_name)
                st.rerun()
        for f_name in files:
            if st.button(f"📝 {f_name}", key=f"sidebar_file_{f_name}_open", use_container_width=True):
                st.session_state.current_file = os.path.join(st.session_state.current_path, f_name)
                try:
                    with open(st.session_state.current_file, "r", encoding="utf-8") as f:
                        st.session_state.file_content = f.read()
                except Exception as e:
                    st.error(f"파일 읽기 오류: {e}")
                    st.session_state.file_content = ""
                st.rerun()
    except Exception as e:
        st.error(f"디렉토리 접근 오류: {e}")

    st.header("💡 도움말")
    st.info(
        """
        **🚀 AI Code Agent 사용법**

        1.  **API 키 설정 (선택 사항):**
            *   사이드바에서 Gemini API 키를 입력합니다.
            *   (입력하지 않으면 로컬 Ollama 모델만 사용 가능)

        2.  **파일 작업:**
            *   사이드바 파일 탐색기를 통해 파일을 열거나, 새 파일을 생성하세요.

        3.  **AI와 상호작용 준비:**
            *   채팅창 상단에서 **AI 모델**을 선택합니다.
            *   필요시, **'📎 참고 파일 관리'**에서 AI에게 컨텍스트로 제공할 파일을 추가하세요.
            *   이미지 분석이 필요하면, **'🖼️ 이미지 첨부'**를 사용하세요.

        4.  **AI에게 요청:**
            *   코드 에디터에서 코드를 작성하거나 수정한 후, 채팅창에 질문을 입력하세요.
            *   코드 생성, 설명, 수정 등 다양한 작업을 요청할 수 있습니다.

        5.  **AI 제안 처리:**
            *   AI가 파일 생성/코드 변경 등을 제안하면, 자동 실행을 **사전 승인**하거나,
            *   각 제안을 **수동으로 검토**하여 수락/거절할 수 있습니다.
        """
    )
    st.markdown("---")
    st.subheader("쉬운 예시: Python 함수 생성")
    st.code("Python으로 두 숫자를 더하는 함수 만들어줘", language="text")


# --- Main Application Area ---
# col1: Editor, Terminal (기존과 동일하게 유지)
# ... (col1 내용 전체)
col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("[필로소피 AI 교육] AI Code Agent")
    if st.session_state.current_file:
        st.write(f"현재 편집 중인 파일: `{st.session_state.current_file}`")
    else:
        st.info("왼쪽 파일 탐색기에서 파일을 선택하거나, 아래 에디터에 직접 코드를 입력하세요.")

    edited_code = st_ace(
        value=st.session_state.file_content,
        language="python", 
        theme="tomorrow_night_blue", 
        keybinding="vscode",
        font_size=14,
        height=400, 
        wrap=True,
        auto_update=True, 
    )
    if edited_code != st.session_state.file_content:
        st.session_state.file_content = edited_code

    if st.button("💾 파일 저장", key="save_file"):
        if st.session_state.current_file:
            try:
                with open(st.session_state.current_file, "w", encoding="utf-8") as f:
                    f.write(st.session_state.file_content) 
                st.success(f"파일 '{st.session_state.current_file}'이(가) 성공적으로 저장되었습니다.")
            except Exception as e:
                st.error(f"파일 저장 중 오류 발생: {e}")
        else:
            save_path_input = st.text_input("새 파일 이름 (예: my_code.py):", "new_file.py", key="save_path_input_main")
            if save_path_input:
                full_save_path = os.path.join(st.session_state.current_path, save_path_input)
                try:
                    with open(full_save_path, "w", encoding="utf-8") as f:
                        f.write(st.session_state.file_content) 
                    st.success(f"파일 '{full_save_path}'이(가) 성공적으로 저장되었습니다.")
                    st.session_state.current_file = full_save_path
                    st.rerun()
                except Exception as e:
                    st.error(f"파일 저장 중 오류 발생: {e}")
            else:
                st.warning("파일을 저장하려면 파일 이름을 입력하세요.")

    st.markdown("---") 
    st.subheader("💻 터미널")
    st.info("⚠️ 주의: 터미널 명령어는 현재 시스템에서 직접 실행됩니다. 주의해서 사용하세요.")
    terminal_command = st.text_input("실행할 명령어 입력 (예: ls -l, pip freeze):", key="terminal_cmd")
    if st.button("명령어 실행", key="run_terminal_cmd"):
        if terminal_command:
            try:
                result = subprocess.run(
                    terminal_command.split(),
                    capture_output=True,
                    text=True,
                    cwd=st.session_state.current_path,
                    check=False, 
                    shell= (os.name == 'nt') 
                )
                if result.stdout:
                    st.text_area("결과:", value=result.stdout, height=200, key="terminal_output_success")
                if result.stderr:
                    st.text_area("오류:", value=result.stderr, height=150, key="terminal_output_error")
                if result.returncode != 0 and not result.stderr: 
                    st.warning(f"명령어가 종료 코드 {result.returncode}(으)로 완료되었습니다.")
            except FileNotFoundError:
                st.error(f"명령어를 찾을 수 없습니다: '{terminal_command.split()[0]}'. PATH 환경변수를 확인하거나 전체 경로를 입력하세요.")
            except Exception as e:
                st.error(f"터미널 명령어 실행 중 예기치 않은 오류 발생: {e}")
        else:
            st.warning("실행할 명령어를 입력하세요.")
    st.markdown("---")
    st.subheader("간단한 사용 예시")
    st.code("python --version", language="bash")
    if os.name == 'nt': st.code("dir", language="bash")
    else: st.code("ls -la", language="bash")


# --- AI Chat Area (col2) ---
with col2:
    st.subheader("💬 AI 채팅")

    # --- 상단 컨트롤 영역 ---
    with st.container():
        st.selectbox(
            "🧠 모델:",
            options=AVAILABLE_MODELS,
            key="selected_model",
            label_visibility="collapsed"
        )
        # st.markdown("---_chat_controls_divider---") # 구분선 제거 또는 다른 방식으로

        # 참고 파일 표시 및 관리 UI 완전 제거 (ref_files_expander 관련 코드 전체 삭제)

        # 이미지 업로드 및 관리 UI 완전 제거 (img_uploader_expander 관련 코드 전체 삭제)
        
        st.divider()

    # 채팅 입력창
    prompt_text = st.chat_input("AI에게 질문하기...") # 변수명 변경 (prompt와 혼동 방지)

    # --- 채팅 메시지 표시 영역 ---
    chat_container = st.container()
    with chat_container:
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    # AI 답변을 st.expander로 감싸서 표시 (기본적으로 펼쳐짐)
                    with st.expander("AI 응답 보기", expanded=True):
                        st.write(msg["content"])
                else:
                    st.write(msg["content"]) # 사용자 메시지는 그대로 표시
    

    if prompt_text: # 사용자가 채팅 입력을 했을 때
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        st.session_state.pre_approval_decision = None 
        st.session_state.actionable_proposals_from_last_response = None 
        
        with st.chat_message("assistant"):
            chat_placeholder = st.empty()
            
            user_question = prompt_text # 실제 사용자 질문 텍스트
            guidance_for_ai = (
                "\n\n(AI에게: "
                "코드 변경을 제안할 때는, 어떤 파일의 어느 부분이 (예: 몇 번째 줄, 어떤 함수/클래스, 변수 등) "
                "어떻게 변경되는지 구체적으로 설명하고, 그 다음 변경된 전체 코드를 마크다운 코드 블록으로 제공해주세요. "
                "새 파일 생성을 제안할 경우, 각 파일마다 명확하게 `CREATE_FILE: 경로/파일명.확장자` 형식으로 파일명을 첫 줄에 명시하고, "
                "그 다음 줄부터 파일 내용을 마크다운 코드 블록으로 제공해주세요. 예시:\n"
                "CREATE_FILE: src/utils.py\n"
                "```python\n"
                "def new_helper_function():\n"
                "    print(\"Hello from new file!\")\n"
                "```\n"
                "여러 파일을 생성해야 한다면 각 파일 정보를 위 형식으로 반복해주세요. "
                "답변은 최대한 간결하고 명확하게, 핵심 내용 위주로 작성해주세요.)"
            )

            contextual_prompt_parts = []
            # 참고 파일 컨텍스트 구성 로직 완전 제거
            
            current_editor_content = st.session_state.file_content
            current_file_path = st.session_state.current_file

            if current_editor_content and current_file_path:
                contextual_prompt_parts.append(f'''## 현재 열린 파일: `{current_file_path}`
```
{current_editor_content}
```

''')
            elif current_editor_content and not current_file_path: 
                contextual_prompt_parts.append(f'''## 현재 에디터 내용 (저장되지 않은 파일):
```
{current_editor_content}
```

''')
            
            contextual_prompt_parts.append(f"""## 사용자 질문:
{user_question}

{guidance_for_ai}""")
            final_text_prompt_for_ai = "\n".join(contextual_prompt_parts)
            
            ai_full_response = get_ai_response(final_text_prompt_for_ai, chat_placeholder)
            
            st.session_state.messages.append({"role": "assistant", "content": ai_full_response})

            if ai_full_response:
                proposals = []
                file_creation_proposals = extract_file_creation_proposals(ai_full_response)
                if file_creation_proposals:
                    for proposal in file_creation_proposals:
                        proposals.append({
                            "type": "create_file",
                            "filename": proposal["filename"],
                            "content": proposal["content"]
                        })
                
                if not proposals: 
                    extracted_code = extract_code_from_markdown(ai_full_response)
                    if extracted_code:
                        proposals.append({
                            "type": "apply_to_editor",
                            "code": extracted_code
                        })
                
                if proposals:
                    st.session_state.actionable_proposals_from_last_response = proposals
                # 이미지는 get_ai_response에서 성공적으로 처리된 후 비워지므로 여기서 별도 처리 안 함 -> 이 주석도 의미 없어짐 (이미지 기능 없음)
            st.rerun()

    # --- 사전 승인 요청 UI --- 
    # ... (기존 사전 승인 UI 로직 유지)
    if st.session_state.actionable_proposals_from_last_response and st.session_state.pre_approval_decision is None:
        st.markdown("---")
        st.info("💡 AI가 다음 작업을 제안합니다. 자동 실행을 허용하시겠습니까?")
        for prop_idx, prop_item in enumerate(st.session_state.actionable_proposals_from_last_response):
            if prop_item['type'] == 'create_file':
                st.caption(f"  - 파일 생성: `{prop_item['filename']}`")
            elif prop_item['type'] == 'apply_to_editor':
                st.caption(f"  - 현재 에디터에 코드 적용")
        
        col_approve, col_manual_review = st.columns(2)
        with col_approve:
            if st.button("✅ 예, 자동 실행 허용", key="pre_approve_yes", use_container_width=True):
                st.session_state.pre_approval_decision = True
                st.rerun()
        with col_manual_review:
            if st.button("❌ 아니오, 수동 검토 요청", key="pre_approve_no", use_container_width=True):
                st.session_state.pre_approval_decision = False
                st.rerun()
    
    # --- 사전 승인 결정 후 제안 처리 로직 --- 
    # ... (기존 사전 승인 결정 후 처리 로직 유지)
    if st.session_state.actionable_proposals_from_last_response and st.session_state.pre_approval_decision is not None:
        proposals_to_process = list(st.session_state.actionable_proposals_from_last_response) 
        st.session_state.actionable_proposals_from_last_response = None 

        if st.session_state.pre_approval_decision is True: 
            st.markdown("---")
            st.write("🚀 사전 승인된 AI 제안 자동 실행 중...")
            for idx, action in enumerate(proposals_to_process):
                action_key_prefix = f"auto_action_{idx}_{action['type']}"
                if action["type"] == "create_file":
                    filename_to_create = os.path.basename(action['filename'])
                    if not filename_to_create or filename_to_create == "." or filename_to_create == "..":
                        st.error(f"  파일명 오류: '{action['filename']}' (으)로 파일 생성 불가.")
                        continue
                    new_file_full_path = os.path.join(st.session_state.current_path, filename_to_create)
                    try:
                        os.makedirs(os.path.dirname(new_file_full_path), exist_ok=True)
                        with open(new_file_full_path, "w", encoding="utf-8") as f:
                            f.write(action['content'])
                        st.success(f"  ✅ 자동 생성됨: '{new_file_full_path}'")
                        st.session_state.current_file = new_file_full_path
                        st.session_state.file_content = action['content']
                    except Exception as e:
                        st.error(f"  ❌ 파일 '{new_file_full_path}' 자동 생성 중 오류: {e}")
                elif action["type"] == "apply_to_editor":
                    try:
                        st.session_state.file_content = action["code"]
                        st.success("  ✅ 코드가 현재 에디터에 자동으로 적용되었습니다.")
                    except Exception as e:
                        st.error(f"  ❌ 현재 에디터에 코드 자동 적용 중 오류: {e}")
            st.session_state.pre_approval_decision = None 
            st.rerun() 

        elif st.session_state.pre_approval_decision is False: 
            if proposals_to_process: 
                if not st.session_state.pending_actions_queue: 
                    st.session_state.pending_actions_queue.extend(proposals_to_process)
                    st.info("AI 제안이 수동 검토 큐에 추가되었습니다. 아래에서 확인하세요.")
                else:
                    st.warning("이미 수동 검토 대기 중인 제안이 있습니다. 먼저 처리해주세요.") 
            st.session_state.pre_approval_decision = None 
            st.rerun()

    # --- 수동 AI 제안 검토 UI 섹션 (pending_actions_queue 처리) ---
    # ... (기존 수동 검토 UI 로직 유지)
    if st.session_state.get("pending_actions_queue") and len(st.session_state.pending_actions_queue) > 0:
        action = st.session_state.pending_actions_queue[0]
        st.markdown("---")
        st.subheader(f"🤖 AI 제안 검토 ({len(st.session_state.pending_actions_queue)}개 남음)")
        # ... (이하 파일 생성/에디터 적용 로직은 기존과 동일하게 유지)
        if action["type"] == "create_file":
            st.write(f"AI가 다음 파일 생성을 제안합니다: `{action['filename']}`")
            st.code(action["content"], language="python")
            col_accept, col_reject = st.columns(2)
            with col_accept:
                if st.button("✅ 제안 수락 (파일 생성)", key="accept_create_file", use_container_width=True):
                    proposed_filename_from_ai = action['filename']
                    filename_to_create = os.path.basename(proposed_filename_from_ai)
                    if not filename_to_create or filename_to_create == "." or filename_to_create == "..":
                        st.error(f"AI가 제안한 파일명 '{proposed_filename_from_ai}'(으)로부터 유효한 파일명을 추출할 수 없어 파일을 생성할 수 없습니다.")
                        st.session_state.pending_actions_queue.pop(0)
                        st.rerun()
                    else:
                        new_file_full_path = os.path.join(st.session_state.current_path, filename_to_create)
                        try:
                            os.makedirs(os.path.dirname(new_file_full_path), exist_ok=True)
                            with open(new_file_full_path, "w", encoding="utf-8") as f:
                                f.write(action['content'])
                            st.session_state.current_file = new_file_full_path
                            st.session_state.file_content = action['content']
                            st.success(f"파일 '{new_file_full_path}'이(가) 현재 폴더에 성공적으로 생성되었습니다.")
                            st.session_state.pending_actions_queue.pop(0)
                            st.rerun()
                        except Exception as e:
                            st.error(f"파일 '{new_file_full_path}' 생성 중 오류 발생: {e}")
                            st.session_state.pending_actions_queue.pop(0)
                            st.rerun()
            with col_reject:
                if st.button("❌ 제안 거절", key="reject_create_file", use_container_width=True):
                    st.session_state.pending_actions_queue.pop(0)
                    st.info("파일 생성 제안이 거절되었습니다.")
                    st.rerun()
        elif action["type"] == "apply_to_editor":
            st.write("AI가 현재 에디터에 다음 코드 적용을 제안합니다:")
            st.code(action["code"], language="python")
            col_accept, col_reject = st.columns(2)
            with col_accept:
                if st.button("✅ 제안 수락 (에디터 적용)", key="accept_apply_code", use_container_width=True):
                    st.session_state.file_content = action["code"]
                    st.success("코드가 에디터에 적용되었습니다.")
                    st.session_state.pending_actions_queue.pop(0)
                    st.rerun()
            with col_reject:
                if st.button("❌ 제안 거절", key="reject_apply_code", use_container_width=True):
                    st.session_state.pending_actions_queue.pop(0)
                    st.info("코드 적용 제안이 거절되었습니다.")
                    st.rerun()

# --- Footer (Optional) ---
st.markdown("---")
st.markdown("만든이: 필로소피 AI 교육", unsafe_allow_html=True)
