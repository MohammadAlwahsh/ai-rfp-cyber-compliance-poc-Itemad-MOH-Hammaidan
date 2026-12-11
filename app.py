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

# إعدادات الصفحة الاحترافية
st.set_page_config(
    page_title="Universal Multi-LLM Enterprise RFP & Security Auditor",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ المساعد الذكي الشامل لتحليل المناقصات والتدقيق الأمني (Universal Multi-LLM RAG)")
st.markdown("**معمارية ذكاء اصطناعي مؤسسية مرنة (Model-Agnostic Router) تدعم 7 مزودين عالميين مع توثيق إلزامي بأرقام الصفحات.**")

# إعدادات المزودين المتوافقين مع معيار OpenAI API
PROVIDER_CONFIGS = {
    "Google Gemini (مجاني)": {
        "type": "gemini",
        "model": "gemini-3.5-flash-lite",
        "key_label": "مفتاح Google Gemini API (مجاني):"
    },
    "Anthropic Claude (Claude 3.5 Sonnet)": {
        "type": "anthropic",
        "model": "claude-3-5-sonnet-latest",
        "key_label": "مفتاح Anthropic Claude API:"
    },
    "OpenAI ChatGPT (GPT-4o-mini)": {
        "type": "openai_compatible",
        "base_url": "https://openai.com",
        "model": "gpt-4o-mini",
        "key_label": "مفتاح OpenAI API:"
    },
    "xAI Grok (Grok-2)": {
        "type": "openai_compatible",
        "base_url": "https://x.ai",
        "model": "grok-2-latest",
        "key_label": "مفتاح xAI (Grok) API:"
    },
    "DeepSeek (DeepSeek-Chat)": {
        "type": "openai_compatible",
        "base_url": "https://deepseek.com",
        "model": "deepseek-chat",
        "key_label": "مفتاح DeepSeek API:"
    },
    "Z.ai / Zhipu (GLM-4-Plus)": {
        "type": "openai_compatible",
        "base_url": "https://bigmodel.cn",
        "model": "glm-4-plus",
        "key_label": "مفتاح Z.ai (Zhipu GLM) API:"
    },
    "FreeAI / OpenRouter (نماذج مجانية متعددة)": {
        "type": "openai_compatible",
        "base_url": "https://openrouter.ai",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "key_label": "مفتاح OpenRouter / FreeAI API (مجاني):"
    }
}

# الشريط الجانبي
with st.sidebar:
    st.header("⚙️ إعدادات النظام (Universal Router)")
    
    selected_provider = st.selectbox(
        "اختر محرك التحليل الذكي (LLM Provider):",
        list(PROVIDER_CONFIGS.keys())
    )
    
    provider_info = PROVIDER_CONFIGS[selected_provider]
    
    gemini_key = st.text_input(
        "مفتاح Google Gemini API (مطلوب دائماً للفهرسة المجانية):",
        type="password",
        help="يُستخدم لبناء فهرس البحث المتجه (Embeddings) مجاناً لجميع النماذج."
    )
    
    secondary_key = ""
    if provider_info["type"] != "gemini":
        secondary_key = st.text_input(provider_info["key_label"], type="password")
    
    analysis_mode = st.selectbox(
        "اختر وضع التحليل:",
        [
            "تحليل كراسات المناقصات الحكومية (RFP & Bid Analysis)",
            "تدقيق الأمن السيبراني والشبكات (Cybersecurity & Policy Audit)"
        ]
    )
    
    max_pages = st.slider("الحد الأقصى للصفحات المفهرسة:", min_value=5, max_value=100, value=25)
    
    st.info(f"النموذج النشط حالياً:\n**{provider_info['model']}**")
    st.markdown("---")
    st.markdown("**أمثلة لأسئلة سريعة:**")
    if "RFP" in analysis_mode:
        st.markdown("- استخرج المتطلبات الفنية والأمنية الإلزامية في جدول.")
        st.markdown("- ما هي شروط التسليم والضمانات ومؤشرات الأداء (SLAs)؟")
    else:
        st.markdown("- استخرج ضوابط أمن الشبكات والتحكم في الوصول (Access Control).")
        st.markdown("- ما هي الثغرات أو المتطلبات غير المستوفاة حسب معايير الحماية؟")

@st.cache_data
def extract_pdf_chunks(file_bytes, max_pages_limit):
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    total_pages = min(len(reader.pages), max_pages_limit)
    for page_num in range(total_pages):
        text = reader.pages[page_num].extract_text()
        if text and text.strip():
            clean_text = " ".join(text.split())
            chunk_size = 1200
            for i in range(0, len(clean_text), chunk_size):
                sub_text = clean_text[i:i + chunk_size]
                if len(sub_text) > 50:
                    chunks.append({
                        "text": sub_text,
                        "page": page_num + 1
                    })
    return chunks, len(reader.pages)

@st.cache_resource(show_spinner=False)
def build_vector_index(_chunks, _api_key, file_id):
    client = genai.Client(api_key=_api_key)
    texts = [c["text"] for c in _chunks]
    embeddings_list = []
    
    batch_size = 10
    progress_bar = st.progress(0)
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        retries = 3
        while retries > 0:
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                for emb in res.embeddings:
                    embeddings_list.append(emb.values)
                break
            except Exception as e:
                if "429" in str(e) and retries > 1:
                    st.toast("⏳ تم الوصول للحد المؤقت، جاري الانتظار 20 ثانية للاستكمال تلقائياً...")
                    time.sleep(20)
                    retries -= 1
                else:
                    raise e
        
        progress_bar.progress(min((i + batch_size) / len(texts), 1.0))
        if i + batch_size < len(texts):
            time.sleep(2)
            
    progress_bar.empty()
    embeddings = np.array(embeddings_list).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def generate_llm_response(provider_cfg, g_client, sec_key, sys_prompt, user_msg):
    p_type = provider_cfg["type"]
    model_name = provider_cfg["model"]
    
    if p_type == "gemini":
        response = g_client.models.generate_content(
            model=model_name,
            contents=user_msg,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.1
            )
        )
        return response.text
        
    elif p_type == "anthropic":
        c_client = anthropic.Anthropic(api_key=sec_key.strip())
        c_response = c_client.messages.create(
            model=model_name,
            max_tokens=2048,
            temperature=0.1,
            system=sys_prompt,
            messages=[{"role": "user", "content": user_msg}]
        )
        return c_response.content[0].text
        
    elif p_type == "openai_compatible":
        o_client = OpenAI(
            api_key=sec_key.strip(),
            base_url=provider_cfg["base_url"]
        )
        o_response = o_client.chat.completions.create(
            model=model_name,
            temperature=0.1,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg}
            ]
        )
        return o_response.choices[0].message.content

uploaded_file = st.file_uploader("ارفع ملف PDF (كراسة شروط أو وثيقة سياسات أمن شبكات)", type=["pdf"])

if uploaded_file and gemini_key:
    if provider_info["type"] != "gemini" and not secondary_key:
        st.warning(f"⚠️ يرجى إدخال {provider_info['key_label']} في القائمة الجانبية للمتابعة.")
    else:
        try:
            clean_gemini_key = gemini_key.strip()
            g_client = genai.Client(api_key=clean_gemini_key)
            file_bytes = uploaded_file.getvalue()
            
            with st.spinner("جاري قراءة الوثيقة وفهرسة الصفحات..."):
                chunks, total_doc_pages = extract_pdf_chunks(file_bytes, max_pages)
                if not chunks:
                    st.error("تعذر استخراج النص. يرجى التأكد أن الملف نصي وليس صوراً ممسوحة ضوئياً.")
                else:
                    file_identifier = f"{uploaded_file.name}_{len(file_bytes)}_{max_pages}"
                    index = build_vector_index(chunks, clean_gemini_key, file_identifier)
                    st.success(f"تمت فهرسة {len(chunks)} مقطعاً (من أول {min(total_doc_pages, max_pages)} صفحة من أصل {total_doc_pages}) بنجاح!")

                    user_query = st.text_input("اطرح سؤالك التحليلي (بالعربية أو الإنجليزية):")

                    if user_query:
                        with st.spinner(f"جاري التحليل باستخدام {selected_provider}..."):
                            q_res = g_client.models.embed_content(
                                model="gemini-embedding-001",
                                contents=[user_query]
                            )
                            q_vector = np.array([q_res.embeddings[0].values]).astype("float32")
                            
                            k = min(6, len(chunks))
                            distances, indices = index.search(q_vector, k=k)
                            retrieved_chunks = [chunks[i] for i in indices[0]]

                            context_str = ""
                            for item in retrieved_chunks:
                                context_str += f"\n--- [صفحة {item['page']}] ---\n{item['text']}\n"

                            system_prompt = f"""أنت مهندس نشر ميداني للذكاء الاصطناعي وخبير أمن سيبراني وحلول مؤسسية (Forward Deployed AI & Security Architect).
                            الوضع الحالي: {analysis_mode}.
                            مهمتك تقديم تحليل دقيق واحترافي بناءً على السياق المرفق فقط.
                            القواعد الإلزامية:
                            1. وثق كل معلومة أو متطلب بذكر رقم الصفحة بهذا الشكل [صفحة X].
                            2. إذا لم تجد الإجابة في السياق المرفق، اذكر بوضوح: 'هذه المعلومة غير متوفرة في الأجزاء المستخرجة من الوثيقة'.
                            3. قدم الإجابة في شكل نقاط تنفيذية واضحة أو جدول امتثال (Compliance Matrix) عند الطلب."""

                            user_message = f"السياق المستخرج:\n{context_str}\n\nالسؤال: {user_query}"

