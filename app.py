import os
import tempfile
import pandas as pd
import streamlit as st
from fpdf import FPDF
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)
st.set_page_config(page_title="VendorAudit-AI | Hybrid RAG", page_icon="🧾", layout="wide")
st.title("🧾 VendorAudit-AI: Automated Contract & Invoice Audit Agent")
st.caption("Hybrid RAG (BM25 Keyword + FAISS MMR Semantic Search) • Financial Leakage Detection • Auto Dispute Email")

@st.cache_resource
def build_hybrid_retriever(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    docs = splitter.split_documents(pages)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)

    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 6

    mmr = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 12, "lambda_mult": 0.5}
    )
    return bm25, mmr

def hybrid_search(bm25, mmr, query: str) -> str:
    docs = bm25.invoke(query) + mmr.invoke(query)
    seen = set()
    unique_chunks = []
    for d in docs:
        if d.page_content not in seen:
            seen.add(d.page_content)
            page_num = d.metadata.get("page", 0) + 1
            unique_chunks.append(f"[Page {page_num}]: {d.page_content}")
    return "\n\n".join(unique_chunks)

def make_pdf(text: str) -> str:
    clean = (
        text.replace("—", "-").replace("–", "-").replace("‑", "-")
            .replace("₹", "Rs. ").replace("’", "'").replace("“", '"').replace("”", '"')
            .replace("•", "-").replace("\u202f", " ").replace("\xa0", " ")
            .replace("**", "").replace("### ", "").replace("## ", "")
    )
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "VendorAudit-AI: Financial Contract & Invoice Audit Report", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 6, clean.encode("latin-1", "replace").decode("latin-1"))
    out_path = "Vendor_Audit_Report.pdf"
    pdf.output(out_path)
    return out_path

# साइडबार अपलोड और सैंपल विकल्प
st.sidebar.header("📂 Upload Documents")
pdf_file = st.sidebar.file_uploader("Upload Vendor Contract (PDF)", type=["pdf"])
csv_file = st.sidebar.file_uploader("Upload Invoices (CSV)", type=["csv"])
st.sidebar.info("Leave empty to run with default 6-page Master Contract & 25 Invoices sample.")

# डेटा लोड करना
if pdf_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        contract_path = tmp.name
else:
    contract_path = "data/vendor_master_contract.pdf"

df_invoices = pd.read_csv(csv_file) if csv_file else pd.read_csv("data/monthly_invoices.csv")

# इनवॉइस प्रिव्यू और क्विक मेट्रिक्स
c1, c2, c3 = st.columns(3)
c1.metric("Total Invoices Loaded", len(df_invoices))
c2.metric("Unique SKUs", df_invoices["SKU"].nunique())
total_billed = (df_invoices["Quantity"] * df_invoices["Billed_Unit_Price"] * (1 + df_invoices["GST_Percent"] / 100)).sum()
c3.metric("Total Billed Value (Incl. GST)", f"Rs. {total_billed:,.0f}")

with st.expander("📄 Preview Uploaded Invoice Data", expanded=False):
    st.dataframe(df_invoices, use_container_width=True)

if st.button("🚀 Run Hybrid AI Audit", type="primary"):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            api_key = ""
    if not api_key or not api_key.startswith("gsk_"):
        st.error("❌ Invalid or missing GROQ_API_KEY! Please verify your key in .env or Streamlit Secrets.")
        st.stop()
    with st.spinner("🔍 Running Hybrid Retrieval (BM25 + FAISS MMR) on Contract PDF..."):
        bm25_ret, mmr_ret = build_hybrid_retriever(contract_path)
        unique_skus = " ".join(df_invoices["SKU"].astype(str).unique())
        contract_terms = hybrid_search(bm25_ret, mmr_ret, f"{unique_skus} bulk discount GST late delivery penalty unapproved")

    with st.spinner("🧠 Auditing all invoices against contract clauses with Llama/GPT-OSS..."):
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, groq_api_key=api_key)
        prompt = ChatPromptTemplate.from_template("""
You are a strict Enterprise Financial Audit AI. Compare the Invoice Data against the provided Contract Terms.

Contract Terms:
{contract_terms}

Invoice Data:
{invoice_data}

STRICT AUDIT INSTRUCTIONS:
1. Check every invoice for:
   - Base Unit Price violations
   - Missing Bulk/Volume Discounts (check exact quantity thresholds)
   - Incorrect GST % slabs
   - Late Delivery SLA Penalties (5% on subtotal if Delivery_Delay_Days > 0)
   - Unapproved SKUs not listed in the contract
   - Duplicate Invoice_ID or PO_Number
2. Present output in 3 clear sections:
   - **Section 1: Executive Financial Summary** (Total Invoices Checked, Total Violations Found, Total Overcharge/Leakage Saved in Rs.)
   - **Section 2: Detailed Audit Table** (Columns: Invoice_ID | SKU | Status (PASS/VIOLATION) | Leakage (Rs.) | Reason with Exact Clause & Page Citation)
   - **Section 3: Ready-to-Send Vendor Dispute Email** (A formal email to the vendor listing only the VIOLATION invoices, exact clause citations, and total recovery amount in Rs.)
""")
        chain = prompt | llm
        report = chain.invoke({
            "contract_terms": contract_terms,
            "invoice_data": df_invoices.to_string(index=False)
        }).content
        pdf_out = make_pdf(report)

    st.success("✅ Audit Complete!")
    st.markdown(report)
    with open(pdf_out, "rb") as f:
        st.download_button("📥 Download Official Audit & Dispute Report (PDF)", f, file_name="VendorAudit_AI_Report.pdf", mime="application/pdf")
