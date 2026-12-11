# 🛡️ Enterprise Multi-LLM RFP & Cybersecurity Compliance Auditor (Multi-Doc RAG)

> **🚀 Live Interactive Demo:** [Launch Application on Streamlit Cloud](https://streamlit.app)
> **💻 Source Code:** [GitHub Repository](https://github.com/MohammadAlwahsh/ai-rfp-cyber-compliance-poc-Itemad-MOH-Hammaidan)


> **Live Interactive Demo:** [Launch Application on Streamlit Cloud](https://ai-rfp-cyber-compliance-poc-itemad-moh-hammaidan-e3fdsbfuwcwwb.streamlit.app/)

---

## 📌 Executive Summary
In regulated enterprise environments—such as **Government Procurement (RFPs)**, **Healthcare Digital Transformation**, and **Network/Cybersecurity Governance**—technical teams spend dozens of hours manually cross-referencing multi-document tender specifications and security policies. 

Built from a **Forward Deployed Engineer (FDE)** perspective, this Proof-of-Concept (PoC) demonstrates a production-oriented, **Model-Agnostic Retrieval-Augmented Generation (RAG)** system capable of ingesting multiple complex PDF documents simultaneously, retrieving cross-document context locally with zero embedding API latency/cost, and generating strictly grounded compliance analyses with **file-level and page-level citations**.

---

## 🏗️ System Architecture & Engineering Decisions

```text
[Multiple PDF Documents] (RFPs, Technical Specs, Addenda, Security Policies)
       │
       ▼
[1. Ingestion & Chunking Layer] ──► PyPDF extraction + Sliding-Window Chunking (1,200 chars)
       │
       ▼
[2. Local Hybrid Retrieval]     ──► Scikit-Learn TF-IDF (N-gram 1,2) + Cosine Similarity (Zero Quota Cost)
       │
       ▼
[3. Universal LLM Router]       ──► Model-Agnostic Interface + Automatic Fallback (503/429 Resilience)
       │
       ├──► Google Gemini (Auto-Fallback Chain: 3.5 Flash-Lite / 3.1 / 2.5 / 2.0)
       ├──► OpenRouter / FreeAI (Dynamic Open-Source Routing)
       ├──► Anthropic Claude (Claude 3.5 Sonnet)
       ├──► OpenAI (GPT-4o-mini)
       ├──► xAI (Grok-2)
       ├──► DeepSeek (DeepSeek-Chat)
       └──► Z.ai / Zhipu (GLM-4-Plus)
       │
       ▼
[4. Grounded Output & Audit UI] ──► Executive Compliance Matrix + Expandable [File - Page X] Evidence
```

### Key FDE Design Highlights:
1. **Zero-Quota Local Vectorization:** Decouples retrieval from external embedding API rate limits (`429 RESOURCE_EXHAUSTED`) by utilizing an in-memory TF-IDF semantic matrix (`scikit-learn`), indexing 150+ pages in seconds.
2. **Model-Agnostic Universal Router:** Prevents vendor lock-in for enterprise and public-sector clients by routing reasoning tasks across 7 major LLM providers via a unified abstraction layer.
3. **High-Availability Auto-Fallback:** Automatically cascades across fallback model endpoints when encountering transient API capacity spikes (`503 UNAVAILABLE`).
4. **Strict Anti-Hallucination Grounding:** Enforces deterministic system instructions requiring `[Filename - Page X]` citations alongside a side-by-side raw evidence inspector for rapid human-in-the-loop verification.

---

## 🎯 Dual Enterprise Use Cases

* **1. Government & Enterprise Bid Engineering (RFP Analysis):**
  * Cross-references main tender books, special conditions, and technical addenda.
  * Extracts mandatory technical requirements, SLAs, penalties, and compliance matrices.
* **2. Cybersecurity & Network Policy Auditing:**
  * Audits enterprise network architecture and information security policies against regulatory controls (e.g., Access Control, Data Residency, Encryption standards).
  * Identifies compliance gaps with exact policy document references.

---

## 🚀 Quick Start (Local Deployment)

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd ai-rfp-cyber-compliance-poc-itemad-moh-hammaidan
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. **Usage:**
   * Select your preferred LLM provider from the sidebar and enter your API key (supports free-tier keys from Google AI Studio or OpenRouter).
   * Upload one or multiple PDF files simultaneously.
   * Query in **Arabic or English** and inspect the cited source chunks in the right-hand evidence panel.

---

## 👨‍💻 Author
**Mohammed Hamaidan**  
*Forward Deployed AI Engineer (FDE) | Enterprise Solutions Architect | Digital Transformation & Cybersecurity Specialist*  
*20+ Years of Experience delivering Mission-Critical Government & Healthcare Systems across Saudi Arabia and Jordan.*
