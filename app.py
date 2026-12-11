import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
import anthropic
from openai import OpenAI
import numpy as np
import faiss
import time
import io

st.set_page_config(page_title="Universal Multi-LLM RFP & Security Auditor", page_icon="🛡️", layout="wide")
st.title("🛡️ المساعد الذكي الشامل لتحليل المناقصات والتدقيق الأمني (Universal Multi-LLM RAG)")
st.markdown("**معمارية ذكاء اصطناعي مؤسسية مرنة (Model-Agnostic Router) تدعم 7 مزودين عالميين مع توثيق إلزامي بأرقام الصفحات.**")

PROVIDERS = {
    "Google Gemini (مجاني)": {"type": "gemini", "model": "gemini-3.5-flash-lite", "label": "مفتاح Google Gemini API:"},
    "Anthropic Claude (Claude 3.5 Sonnet)": {"type": "anthropic", "model": "claude-3-5-sonnet-latest", "label": "مفتاح Anthropic Claude API:"},
    "OpenAI ChatGPT (GPT-4o-mini)": {"type": "openai", "url": "https://openai.com", "model": "gpt-4o-mini", "label": "مفتاح OpenAI API:"},
    "xAI Grok (Grok-2)": {"type": "openai", "url": "https://x.ai", "model": "grok-2-latest", "label": "مفتاح xAI (Grok) API:"},
    "DeepSeek (DeepSeek-Chat)": {"type": "openai", "url": "https://deepseek.com", "model": "deepseek-chat", "label": "مفتاح DeepSeek API:"},
    "Z.ai / Zhipu (GLM-4-Plus)": {"type": "openai", "url": "https://bigmodel.cn", "model": "glm-4-plus", "label": "مفتاح Z.ai (Zhipu GLM) API:"},
    "FreeAI / OpenRouter (نماذج مجانية)": {"type": "openai", "url": "https://openrouter.ai", "model": "meta-llama/llama-3.3-70b-instruct:free", "label": "مفتاح OpenRouter / FreeAI API:"}
}

with st.sidebar:
    st.header("⚙️ إعدادات النظام (Universal Router)")
    selected = st.selectbox("اختر محرك التحليل الذكي:", list(PROVIDERS.keys()))
    cfg = PROVIDERS[selected]
    gemini_key = st.text_input("مفتاح Google Gemini API (مطلوب دائماً للفهرسة):", type="password")
    sec_key = st.text_input(cfg["label"], type="password") if cfg["type"] != "gemini" else ""
    mode = st.selectbox("وضع التحليل:", ["تحليل كراسات المناقصات الحكومية (RFP & Bid Analysis)", "تدقيق الأمن السيبراني والشبكات (Cybersecurity & Policy Audit)"])
    max_pages = st.slider("الحد الأقصى للصفحات المفهرسة:", 5, 100, 25)
    st.info(f"النموذج النشط:\n**{cfg['model']}**")

@st.cache_data
def extract_chunks(file_bytes, limit):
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
    return chunks, len(reader.pages)

@st.cache_resource(show_spinner=False)
def build_index(_chunks, _key, fid):
    client = genai.Client(api_key=_key)
    texts = [c["text"] for c in _chunks]
    embs = []
    bar = st.progress(0)
    for i in range(0, len(texts), 10):
        batch = texts[i:i+10]
        for attempt in range(3):
            try:
                res = client.models.embed_content(model="gemini-embedding-001", contents=batch)
                embs.extend([e.values for e in res.embeddings])
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    st.toast("⏳ انتظار 20 ثانية لتجديد حصة الباقة المجانية...")
                    time.sleep(20)
                else:
                    raise e
        bar.progress(min((i + 10) / len(texts), 1.0))
        if i + 10 < len(texts):
            time.sleep(2)
    bar.empty()
    arr = np.array(embs).astype("float32")
    idx = faiss.IndexFlatL2(arr.shape[1])
    idx.add(arr)
    return idx

def ask_llm(cfg, g_client, s_key, sys_p, u_msg):
    if cfg["type"] == "gemini":
        r = g_client.models.generate_content(model=cfg["model"], contents=u_msg, config=types.GenerateContentConfig(system_instruction=sys_p, temperature=0.1))
        return r.text
    elif cfg["type"] == "anthropic":
        c = anthropic.Anthropic(api_key=s_key.strip())
        r = c.messages.create(model=cfg["model"], max_tokens=2048, temperature=0.1, system=sys_p, messages=[{"role": "user", "content": u_msg}])
        return r.content[0].text
    else:
        o = OpenAI(api_key=s_key.strip(), base_url=cfg["url"])
        r = o.chat.completions.create(model=cfg["model"], temperature=0.1, messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}])
        return r.choices[0].message.content

uploaded = st.file_uploader("ارفع ملف PDF (كراسة شروط أو وثيقة سياسات أمن شبكات)", type=["pdf"])

if uploaded and gemini_key:
    if cfg["type"] != "gemini" and not sec_key:
        st.warning(f"⚠️ يرجى إدخال {cfg['label']} في القائمة الجانبية.")
    else:
        try:
            g_client = genai.Client(api_key=gemini_key.strip())
            f_bytes = uploaded.getvalue()
            with st.spinner("جاري قراءة الوثيقة وفهرسة الصفحات..."):
                chunks, total_p = extract_chunks(f_bytes, max_pages)
                if not chunks:
                    st.error("تعذر استخراج النص. تأكد أن الملف نصي وليس صوراً.")
                else:
                    idx = build_index(chunks, gemini_key.strip(), f"{uploaded.name}_{len(f_bytes)}_{max_pages}")
                    st.success(f"تمت فهرسة {len(chunks)} مقطعاً (من أول {min(total_p, max_pages)} صفحة من أصل {total_p}) بنجاح!")
                    query = st.text_input("اطرح سؤالك التحليلي (بالعربية أو الإنجليزية):")
                    if query:
                        with st.spinner(f"جاري التحليل باستخدام {selected}..."):
                            q_res = g_client.models.embed_content(model="gemini-embedding-001", contents=[query])
                            q_vec = np.array([q_res.embeddings[0].values]).astype("float32")
                            _, indices = idx.search(q_vec, k=min(6, len(chunks)))
                            retrieved = [chunks[i] for i in indices[0]]
                            ctx = "\n".join([f"--- [صفحة {x['page']}] ---\n{x['text']}" for x in retrieved])
                            sys_prompt = f"أنت مهندس نشر ميداني للذكاء الاصطناعي وخبير أمن سيبراني. الوضع: {mode}. وثق كل معلومة بذكر رقم الصفحة [صفحة X] بناءً على السياق المرفق فقط. إذا لم تجد الإجابة قل بوضوح: غير مذكورة في النص المستخرج."
                            ans = ask_llm(cfg, g_client, sec_key, sys_prompt, f"السياق:\n{ctx}\n\nالسؤال: {query}")
                            col1, col2 = st.columns([2, 1])
                            with col1:
                                st.subheader(f"💡 نتيجة التحليل ({selected}):")
                                st.markdown(ans)
                            with col2:
                                st.subheader("📑 الأدلة المرجعية:")
                                for item in retrieved:
                                    with st.expander(f"مرجع من صفحة {item['page']}"):
                                        st.write(item["text"])
        except Exception as e:
            st.error(f"حدث خطأ أثناء التشغيل: {e}")
elif uploaded and not gemini_key:
    st.warning("⚠️ يرجى إدخال مفتاح Google Gemini API في القائمة الجانبية.")
