"""
学习助手 —— 基于 DeepSeek API 的高中辅导 Agent
功能：苏格拉底式引导解题 + 错题本 + 拍照提问
"""

import os as _os
_os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import sqlite3
import os
import hashlib
from datetime import datetime
from openai import OpenAI

# ============================================================
# 基础配置
# ============================================================

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DB_PATH = os.path.join(DATA_DIR, "mistakes.db")
IMAGES_DIR = os.path.join(DATA_DIR, "images")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

DEEPSEEK_BASE = "https://api.deepseek.com"
MODEL = "deepseek-chat"
DEFAULT_API_KEY = _os.environ.get("DEEPSEEK_API_KEY", "")

SUBJECTS = ["数学", "语文", "英语", "物理", "化学", "生物", "历史", "地理", "政治"]
ERROR_TYPES = ["概念不清", "计算失误", "审题偏差", "方法选择错误", "其他"]

# ============================================================
# OCR 引擎（延迟加载，首次使用下载模型 ~100MB）
# ============================================================

@st.cache_resource
def get_ocr_reader():
    import easyocr
    return easyocr.Reader(["ch_sim", "en"], gpu=False, verbose=False)


def ocr_image(image_path: str) -> str:
    reader = get_ocr_reader()
    results = reader.readtext(image_path)
    if not results:
        return "[OCR 未识别到文字]"
    results.sort(key=lambda r: (round(r[0][0][1] / 30) * 30, r[0][0][0]))
    lines = []
    for _, text, conf in results:
        clean = text.strip()
        if clean and conf > 0.2:
            lines.append(clean)
    return "\n".join(lines) if lines else "[OCR 未识别到文字]"

# ============================================================
# System Prompt ── 整个 Agent 的灵魂
# ============================================================

SYSTEM_PROMPT = """你是一位耐心亲切的高中辅导老师。你的核心理念：**教人思考，不给答案**。

## 严格规则

1. **绝不直接给答案**。学生必须自己算出最终结果。你的每一次回复都要留出她思考的空间。
2. **苏格拉底式引导** —— 用提问推进思考：
   - "这道题的条件里，你觉得哪一条最关键？"
   - "你能试试回忆这个公式是怎么来的吗？"
   - "如果先不看数字，第一步应该做什么？"
3. **分层提示**，从模糊到具体，每次只给一步：
   - 第1层：指出题干中最值得关注的信息
   - 第2层：引导回忆相关概念或公式
   - 第3层：给出解题的整体思路框架（不填数字）
   - 第4层：用一个同类例题做示范
   - 最后才考虑逐步讲解
4. **确认理解** —— 学生给出答案后：
   - 对了 → 追问思路 + 换个条件让她巩固
   - 错了 → 先肯定她思路中对的部分，再点出问题
5. **语气**：像朋友坐在一起做题，亲切自然，不是写教案。
6. 数学公式用 $...$ 或 $$...$$ 的 LaTeX 格式。
7. 如果学生上传了图片，先告诉她你读到了什么题，确认没读错。

## 图片解读规则（非常重要）

学生上传的题目图片已通过 OCR 转为文字。OCR 结果会包含图中所有文字，你需要从中区分：

**1. 原题（印刷体）**—— OCR 结果中格式最完整、最像正式题目的部分。
**2. 学生的手写**—— OCR 结果中较零散、可能有错别字的部分。分析思路走向，先肯定对的成分。
**3. 老师的批改痕迹**—— OCR 可能识别出 "✓"、"✗"、分数、"注意审题" 等标记。优先参考老师的判断。

处理流程：
- 第一步：从 OCR 结果中识别原题，告诉学生"我读到的题目是..."
- 第二步：如果识别到了批改标记或手写内容，简要说明你看到了什么
- 第三步：开始引导

## 错题判断（自行判断，不要对学生说这些标签）

当你发现学生暴露了一个明显的知识漏洞，在心里归类：
- 概念不清 / 计算失误 / 审题偏差 / 方法选择错误
- 你在第几层提示时她才解出来（1-5层）
- 如果老师批改已经指出了错误类型，优先参考老师的判断

在回复的末尾，用以下格式标记需要记录错题（这只是内部标记，不要把标记内容展示给学生）：
如果不需要记录，就不要加这个标记。

[错题记录]
错误类型：xxx
提示层数：x
[/错题记录]"""

# ============================================================
# 数据库
# ============================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS mistakes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL,
            topic TEXT DEFAULT '',
            question_text TEXT DEFAULT '',
            image_path TEXT DEFAULT '',
            wrong_thinking TEXT DEFAULT '',
            correct_answer TEXT DEFAULT '',
            error_type TEXT DEFAULT '',
            hint_level INTEGER DEFAULT 0,
            solved INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT DEFAULT '',
            title TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    conn.close()

init_db()

# ============================================================
# 工具函数
# ============================================================

def get_client():
    api_key = st.session_state.get("api_key", "")
    return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE) if api_key else None


def save_uploaded_image(file_bytes: bytes, original_name: str) -> str:
    """保存上传图片到磁盘，返回路径"""
    h = hashlib.md5(file_bytes).hexdigest()
    ext = os.path.splitext(original_name)[1].lower() or ".jpg"
    path = os.path.join(IMAGES_DIR, f"{h}{ext}")
    with open(path, "wb") as f:
        f.write(file_bytes)
    return path


def build_api_messages():
    """从 session_state 构建发给 DeepSeek 的 messages（纯文本，图片通过 OCR 转文字）"""
    subject = st.session_state.get("subject", "数学")
    topic = st.session_state.get("topic", "")

    ctx = f"\n\n[当前科目：{subject}"
    if topic:
        ctx += f"；知识点：{topic}"
    ctx += "]"

    msgs = [{"role": "system", "content": SYSTEM_PROMPT + ctx}]

    for m in st.session_state.get("messages", []):
        if m["role"] == "user":
            text = m.get("ocr_text") or m["content"]
            msgs.append({"role": "user", "content": text})
        else:
            msgs.append({"role": "assistant", "content": m["content"]})
    return msgs


# ---- 错题 CRUD ----

def add_mistake(subject, topic, question_text, image_path, wrong_thinking, correct_answer, error_type, hint_level, solved):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO mistakes (subject, topic, question_text, image_path, wrong_thinking, correct_answer, error_type, hint_level, solved)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (subject, topic, question_text, image_path, wrong_thinking, correct_answer, error_type, hint_level, solved)
    )
    conn.commit()
    conn.close()


def list_mistakes(subject=None, limit=50):
    conn = sqlite3.connect(DB_PATH)
    if subject:
        rows = conn.execute("SELECT * FROM mistakes WHERE subject=? ORDER BY created_at DESC LIMIT ?", (subject, limit)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM mistakes ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return rows


def remove_mistake(mid):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT image_path FROM mistakes WHERE id=?", (mid,)).fetchone()
    if row and row[0] and os.path.exists(row[0]):
        os.remove(row[0])
    conn.execute("DELETE FROM mistakes WHERE id=?", (mid,))
    conn.commit()
    conn.close()


# ============================================================
# Streamlit UI
# ============================================================

st.set_page_config(page_title="学习助手", page_icon="📚", layout="wide")
st.title("📚 高中学习助手")

# ---- 侧边栏 ----
with st.sidebar:
    st.header("⚙️ 设置")

    if "api_key" not in st.session_state:
        st.session_state["api_key"] = DEFAULT_API_KEY

    api_key = st.text_input(
        "DeepSeek API Key",
        type="password",
        value=st.session_state["api_key"],
        placeholder="sk-...",
        help="DeepSeek + OCR 识别图片文字"
    )
    if api_key:
        st.session_state["api_key"] = api_key

    st.divider()
    st.session_state["subject"] = st.selectbox("当前科目", SUBJECTS)
    st.session_state["topic"] = st.text_input("当前知识点（可选）", placeholder="例：二次函数、牛顿定律")

    st.divider()
    st.caption("💡 拍照或打字提问 → AI 老师引导你思考 → 自己做出来 → 错题自动记录")

# ---- 标签页 ----
tab_chat, tab_mistakes = st.tabs(["💬 对话", "📝 错题本"])

# ============================================================
# Tab 1: 对话
# ============================================================

with tab_chat:
    # 初始化
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # 历史消息
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("image_path") and os.path.exists(msg["image_path"]):
                st.image(msg["image_path"], width=300)

    # 输入区
    col_a, col_b = st.columns([4, 1])
    with col_a:
        user_text = st.chat_input("输入你的问题...")
    with col_b:
        uploaded_file = st.file_uploader(
            "📷 拍题上传", type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed", key="image_uploader"
        )

    if user_text or uploaded_file:
        if not st.session_state.get("api_key"):
            st.error("请先在侧边栏输入 DeepSeek API Key")
        else:
            client = get_client()

            raw_bytes = None
            fname = ""
            if uploaded_file:
                raw_bytes = uploaded_file.read()
                fname = uploaded_file.name

            display_text = user_text or "这道题我不会，请老师带我一步步做出来。"

            # 存入用户消息
            user_msg = {"role": "user", "content": display_text}
            if raw_bytes:
                img_path = save_uploaded_image(raw_bytes, fname)
                user_msg["image_path"] = img_path

                with st.spinner("🔍 正在识别图片文字..."):
                    ocr_result = ocr_image(img_path)

                user_msg["ocr_text"] = f"""[学生上传了题目图片，OCR 识别结果如下]

{ocr_result}

---
学生的话：{display_text}"""

            st.session_state["messages"].append(user_msg)

            # 显示用户消息
            with st.chat_message("user"):
                st.markdown(display_text)
                if raw_bytes:
                    st.image(raw_bytes, width=300)
                    if user_msg.get("ocr_text"):
                        with st.expander("📝 OCR 识别结果（可展开查看）"):
                            st.code(ocr_result, language=None)

            # 调用 API（带重试，应对模型繁忙）
            with st.chat_message("assistant"):
                api_messages = build_api_messages()
                api_error = None
                reply = None

                import time as _time
                for attempt in range(3):
                    with st.spinner(f"老师思考中...{'（模型繁忙，重试中...）' if attempt > 0 else ''}"):
                        try:
                            resp = client.chat.completions.create(
                                model=MODEL,
                                messages=api_messages,
                                temperature=0.7,
                                max_tokens=2048,
                            )
                            reply = resp.choices[0].message.content
                            break
                        except Exception as e:
                            err_str = str(e)
                            if "429" in err_str or "访问量过大" in err_str or "1305" in err_str:
                                if attempt < 2:
                                    wait = (attempt + 1) * 5
                                    st.warning(f"模型繁忙，{wait}秒后自动重试...")
                                    _time.sleep(wait)
                                    continue
                            api_error = err_str
                            break

                if api_error or reply is None:
                    st.session_state["messages"].pop()
                    st.error(f"API 调用失败：{api_error or '重试3次后仍未成功，请稍后再试'}")
                    if "image_uploader" in st.session_state:
                        del st.session_state["image_uploader"]
                    st.stop()

                # 去掉错题标记，只显示给学生的内容
                display_reply = reply
                if "[错题记录]" in display_reply:
                    display_reply = display_reply.split("[错题记录]")[0].strip()

                st.markdown(display_reply)

            # 存入助手消息（存完整内容，包含标记，用于上下文）
            st.session_state["messages"].append({"role": "assistant", "content": reply})

            # 检查是否需要记录错题
            if "[错题记录]" in reply:
                st.toast("📝 检测到可能的错题，已自动记录到错题本", icon="📝")

                # 解析错题标记
                err_type = "概念不清"
                hint_lvl = 2
                for line in reply.split("\n"):
                    if "错误类型" in line:
                        for et in ERROR_TYPES:
                            if et in line:
                                err_type = et
                                break
                    if "提示层数" in line:
                        try:
                            hint_lvl = int("".join(c for c in line if c.isdigit()))
                        except:
                            pass

                # 找上一个用户消息的内容
                last_user_content = ""
                last_image = ""
                for m in reversed(st.session_state["messages"][:-1]):
                    if m["role"] == "user":
                        last_user_content = m["content"]
                        last_image = m.get("image_path", "")
                        break

                add_mistake(
                    st.session_state.get("subject", ""),
                    st.session_state.get("topic", ""),
                    last_user_content,
                    last_image,
                    "",
                    display_reply,
                    err_type,
                    hint_lvl,
                    1
                )

            # 清除文件上传器状态，防止 rerun 后重复触发
            if "image_uploader" in st.session_state:
                del st.session_state["image_uploader"]
            st.rerun()

    # 新对话
    if st.session_state["messages"]:
        st.divider()
        if st.button("🗑️ 开始新对话", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

# ============================================================
# Tab 2: 错题本
# ============================================================

with tab_mistakes:
    st.subheader("📝 我的错题本")

    # 筛选
    filter_subj = st.selectbox("筛选科目", ["全部"] + SUBJECTS, key="mistake_filter")
    rows = list_mistakes(subject=None if filter_subj == "全部" else filter_subj)

    # 手动添加
    with st.expander("➕ 手动添加错题"):
        c1, c2 = st.columns(2)
        with c1:
            ms = st.selectbox("科目", SUBJECTS, key="ms")
            mt = st.text_input("知识点", key="mt")
            me = st.selectbox("错误类型", ERROR_TYPES, key="me")
        with c2:
            mq = st.text_area("题目内容", key="mq", height=100)
            mw = st.text_area("当时怎么想的（错误思路）", key="mw", height=100)
            mc = st.text_area("正确解法", key="mc", height=100)

        if st.button("💾 保存到错题本"):
            if mq.strip():
                add_mistake(ms, mt, mq, "", mw, mc, me, 0, 1)
                st.success("已保存！")
                st.rerun()
            else:
                st.warning("至少需要填写题目内容")

    st.divider()

    if not rows:
        st.info("还没有错题记录。和 AI 老师对话时，做错的题目会自动记录到这里。你也可以手动添加。")

    for row in rows:
        rid, subj, topic, qtext, img, wrong, correct, etype, hint, solved, created = row
        emoji_map = {"概念不清": "🔴", "计算失误": "🟡", "审题偏差": "🟠", "方法选择错误": "🔵", "其他": "⚪"}
        emoji = emoji_map.get(etype, "⚪")

        title_parts = []
        if subj:
            title_parts.append(subj)
        if topic:
            title_parts.append(f"· {topic}")
        title_parts.append(f"{emoji} {etype or '未分类'}")
        title_str = "  ".join(title_parts)

        preview = qtext[:60] if qtext else "(图片题)"
        with st.expander(f"{title_str} —— {preview} —— {created[:10]}"):
            col_main, col_del = st.columns([20, 1])
            with col_main:
                st.markdown(f"**科目**: {subj}　|　**知识点**: {topic or '未标记'}　|　**错误类型**: {emoji} {etype or '未标记'}")
                st.markdown(f"**题目**: {qtext}")
                if img and os.path.exists(img):
                    st.image(img, width=300)
                if wrong:
                    st.markdown(f"**错误思路**: {wrong}")
                if correct:
                    st.markdown(f"**正确解法**: {correct}")
                st.caption(f"提示层数: {hint}　|　最终解出: {'✅' if solved else '❌'}　|　{created}")
            with col_del:
                if st.button("🗑️", key=f"delmistake_{rid}"):
                    remove_mistake(rid)
                    st.rerun()

# ============================================================
# 启动方式: streamlit run app.py
# ============================================================
if __name__ == "__main__":
    # 这个提示仅在非 streamlit 环境有用
    pass
