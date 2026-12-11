import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
import numpy as np
import faiss

# إعدادات الصفحة الاحترافية
st.set_page_config(
    page_title="Enterprise AI RFP & Cybersecurity Compliance Auditor",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ المساعد الذكي لتحليل المناقصات والتدقيق الأمني (AI RFP & Cyber Compliance PoC)")
st.markdown("**نظام ذكاء اصطناعي مؤسسي (RAG) لتحليل كراسات الشروط أو وثائق سياسات الأمن السيبراني واستخراج مصفوفة الامتثال مع توثيق أرقام الصفحات.**")

# الشريط الجانبي
with st.sidebar:
    st.header("⚙️ إعدادات النظام (FDE Architecture)")
    api_key = st.text_input("أدخل مفتاح Google Gemini API (مجاني):", type="password")
    
    analysis_mode = st.selectbox(
        "اختر وضع التحليل:",
        [
            "تحليل كراسات المناقصات الحكومية (RFP & Bid Analysis)",
            "تدقيق الأمن السيبراني والشبكات (Cybersecurity & Policy Audit)"
        ]
    )
    
    st.info("البنية التقنية: Hybrid Vector Search (FAISS) + Gemini 2.5 Flash مع ربط إلزامي بأرقام الصفحات لمنع الهلوسة.")
    st.markdown("---")
    st.markdown("**أمثلة لأسئلة سريعة:**")
    if "RFP" in analysis_mode:
        st.markdown("- استخرج المتطلبات الفنية والأمنية الإلزامية في جدول.")
        st.markdown("- ما هي شروط التسليم والضمانات ومؤشرات الأداء (SLAs)؟")
    else:
        st.markdown("- استخرج ضوابط أمن الشبكات والتحكم في الوصول (Access Control).")
        st.markdown("- ما هي الثغرات أو المتطلبات غير المستوفاة حسب معايير الحماية؟")

@st.cache_data
def extract_pdf_chunks(uploaded_file):
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 40]
            if not paragraphs:
                paragraphs = [text.strip()]
            for para in paragraphs:
                chunks.append({
                    "text": para,
                    "page": page_num + 1
                })
    return chunks

def build_vector_index(chunks, client):
    texts = [c["text"] for c in chunks]
    embeddings_list = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )
        for emb in res.embeddings:
            embeddings_list.append(emb.values)
            
    embeddings = np.array(embeddings_list).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

uploaded_file = st.file_uploader("ارفع ملف PDF (كراسة شروط أو وثيقة سياسات أمن شبكات)", type=["pdf"])

if uploaded_file and api_key:
    try:
        client = genai.Client(api_key=api_key.strip())
        
        with st.spinner("جاري فهرسة الوثيقة وبناء قاعدة المتجهات (Vector Index)..."):
            chunks = extract_pdf_chunks(uploaded_file)
            if not chunks:
                st.error("تعذر استخراج النص. يرجى التأكد أن الملف نصي وليس صوراً ممسوحة ضوئياً.")
            else:
                index = build_vector_index(chunks, client)
                st.success(f"تمت معالجة وفهرسة {len(chunks)} فقرة بنجاح!")

                user_query = st.text_input("اطرح سؤالك التحليلي (بالعربية أو الإنجليزية):")

                if user_query:
                    with st.spinner("جاري تحليل المتطلبات واستخراج المراجع..."):
                        q_res = client.models.embed_content(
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

                        response = client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents=f"السياق المستخرج:\n{context_str}\n\nالسؤال: {user_query}",
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt,
                                temperature=0.1
                            )
                        )

                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.subheader("💡 نتيجة التحليل والتدقيق:")
                            st.markdown(response.text)
                        
                        with col2:
                            st.subheader("📑 الأدلة المرجعية من الوثيقة:")
                            for item in retrieved_chunks:
                                with st.expander(f"مرجع من صفحة {item['page']}"):
                                    st.write(item["text"])
    except Exception as e:
        st.error(f"حدث خطأ أثناء الاتصال بالنظام: {e}")

elif uploaded_file and not api_key:
    st.warning("⚠️ يرجى إدخال مفتاح Google Gemini API المجاني من القائمة الجانبية.")
