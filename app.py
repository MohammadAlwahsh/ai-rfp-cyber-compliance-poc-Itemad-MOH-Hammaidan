import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
import anthropic
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import io
import time

st.set_page_config(page_title="Universal Multi-LLM RFP & Security Auditor", page_icon="🛡️", layout="wide")
st.title("🛡️ المساعد الذكي الشامل لتحليل المناقصات والتدقيق الأمني (Universal Multi-LLM RAG)")
st.markdown("**معمارية ذكاء اصطناعي هجينة (Local Hybrid Retrieval + Multi-LLM Router with Auto-Fallback) تدعم 7 مزودين عالميين وتوثق الإجابات بأرقام الصفحات.**")

PROVIDERS = {
    "Google Gemini (مجاني مع تبديل تلقائي عند الازدحام)": {
        "type": "gemini",
        "models": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
        "label": "مفتاح Google Gemini API (مجاني):"
    },
    "FreeAI / OpenRouter (Llama 3.3 70B المجاني)": {
        "type": "openai",
        "host": "openrouter.ai",
        "path": "/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "label": "مفتاح OpenRouter / FreeAI API:"
    },
    "Anthropic Claude (Claude 3.5 Sonnet)": {
        "type": "anthropic",
        "model": "claude-3-5-sonnet-latest",
        "label": "مفتاح Anthropic Claude API:"
    },
    "OpenAI ChatGPT (GPT-4o-mini)": {
        "type": "openai",
        "host": "https://openai.com",
        "path": "/v1",
        "model": "gpt-4o-mini",
        "label": "مفتاح OpenAI API:"
    },
    "xAI Grok (Grok-2)": {
        "type": "openai",
        "host": "api.x.ai",
        "path": "/v1",
        "model": "grok-2-latest",
        "label": "مفتاح xAI (Grok) API:"
    },
    "DeepSeek (DeepSeek-Chat)": {
        "type": "openai",
        "host": "https://deepseek.com",
        "path": "",
        "model": "deepseek-chat",
        "label": "مفتاح DeepSeek API:"
    },
    "Z.ai / Zhipu (GLM-4-Plus)": {
        "type": "openai",
        "host": "open.bigmodel.cn",
        "path": "/api/paas/v4",
        "model": "glm-4-plus",
        "label": "مفتاح Z.ai (Zhipu GLM) API:"
    }
}

with st.sidebar:
    st.header("⚙️ إعدادات النظام (Universal Router)")
    selected = st.selectbox("اختر محرك التحليل الذكي:", list(PROVIDERS.keys()))
    cfg = PROVIDERS[selected]
    api_key = st.text_input(cfg["label"], type="password")
    mode = st.selectbox("وضع التحليل:", ["تحليل كراسات المناقصات الحكومية (RFP & Bid Analysis)", "تدقيق الأمن السيبراني والشبكات (Cybersecurity & Policy Audit)"])
    max_pages = st.slider("الحد الأقصى للصفحات المفهرسة:", 10, 300, 150)
    active_model_display = cfg["models"][0] if cfg["type"] == "gemini" else cfg["model"]
    st.info(f"النموذج الأساسي:\n**{active_model_display}**\n\nالفهرسة: محلية فورية + حماية من الازدحام")

@st.cache_data
def build_local_index(file_bytes, limit):
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    for p in range(min(len(reader.pages), limit)):
        txt = reader.pages[p].extract_text()
        if txt and txt.strip():
            clean = " ".join(txt.split())
            for i in range(0, len(clean), 1200):
                sub = clean[i:i+1200]
                if len(sub) > 50:
                    chunks.append({"text": sub, "page": p + 1})
    if not chunks:
        return None, None, len(reader.pages)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return chunks, (vectorizer, matrix), len(reader.pages)

def ask_llm(cfg, key, sys_p, u_msg):
    clean_key = key.strip()
    if cfg["type"] == "gemini":
        g_client = genai.Client(api_key=clean_key)
        last_err = None
        for m_name in cfg["models"]:
            try:
                r = g_client.models.generate_content(
                    model=m_name,
                    contents=u_msg,
                    config=types.GenerateContentConfig(system_instruction=sys_p, temperature=0.1)
                )
                return r.text, m_name
            except Exception as e:
                last_err = e
                if "503" in str(e) or "429" in str(e) or "404" in str(e):
                    time.sleep(1)
                    continue
                raise e
        raise last_err
    elif cfg["type"] == "anthropic":
        c = anthropic.Anthropic(api_key=clean_key)
        r = c.messages.create(model=cfg["model"], max_tokens=2048, temperature=0.1, system=sys_p, messages=[{"role": "user", "content": u_msg}])
        return r.content[0].text, cfg["model"]
    else:
        full_base_url = "https://" + cfg["host"] + cfg["path"]
        o = OpenAI(api_key=clean_key, base_url=full_base_url)
        r = o.chat.completions.create(model=cfg["model"], temperature=0.1, messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}])
        return r.choices[0].message.content, cfg["model"]

uploaded = st.file_uploader("ارفع ملف PDF (كراسة شروط أو وثيقة سياسات أمن شبكات)", type=["pdf"])

if uploaded:
    f_bytes = uploaded.getvalue()
    chunks, index_data, total_p = build_local_index(f_bytes, max_pages)
    if not chunks:
        st.error("تعذر استخراج النص. تأكد أن الملف نصي وليس صوراً ممسوحة ضوئياً.")
    else:
        st.success(f"تمت فهرسة {len(chunks)} مقطعاً (من {min(total_p, max_pages)} صفحة من أصل {total_p}) محلياً خلال ثوانٍ!")
        if not api_key:
            st.warning(f"⚠️ يرجى إدخال {cfg['label']} في القائمة الجانبية لبدء طرح الأسئلة.")
        else:
            query = st.text_input("اطرح سؤالك التحليلي (بالعربية أو الإنجليزية):")
            if query:
                try:
                    with st.spinner(f"جاري التحليل باستخدام {selected}..."):
                        vectorizer, matrix = index_data
                        q_vec = vectorizer.transform([query])
                        scores = cosine_similarity(q_vec, matrix).flatten()
                        top_k = min(8, len(chunks))
                        top_indices = np.argsort(scores)[::-1][:top_k]
                        retrieved = [chunks[i] for i in top_indices]
                        ctx = "\n".join([f"--- [صفحة {x['page']}] ---\n{x['text']}" for x in retrieved])
                        sys_prompt = f"أنت مهندس نشر ميداني للذكاء الاصطناعي وخبير أمن سيبراني. الوضع: {mode}. وثق كل معلومة بذكر رقم الصفحة [صفحة X] بناءً على السياق المرفق فقط. إذا لم تجد الإجابة قل بوضوح: غير مذكورة في النص المستخرج."
                        ans, used_model = ask_llm(cfg, api_key, sys_prompt, f"السياق:\n{ctx}\n\nالسؤال: {query}")
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.subheader(f"💡 نتيجة التحليل (النموذج: {used_model}):")
                            st.markdown(ans)
                        with col2:
                            st.subheader("📑 الأدلة المرجعية:")
                            for item in retrieved:
                                with st.expander(f"مرجع من صفحة {item['page']}"):
                                    st.write(item["text"])
                except Exception as e:
                    st.error(f"حدث خطأ أثناء الاتصال بالنموذج: {e}")
