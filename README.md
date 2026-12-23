🧾 VendorAudit-AI: Hybrid RAG Contract & Invoice Reconciliation Agent

An enterprise-grade Financial Audit & Procurement Compliance Agent that cross-verifies structured monthly vendor invoices (CSV) against unstructured multi-page supply contracts (PDF) using Hybrid RAG (BM25 + FAISS MMR) to detect overcharging, missing volume discounts, GST mismatches, SLA penalties, and unapproved SKUs.

🚀 Key Features

• Hybrid Retrieval Architecture (BM25 + FAISS MMR): Combines lexical keyword search (for exact alphanumeric SKU codes and clause numbers) with Maximal Marginal Relevance vector search (for discount tiers and penalty rules) with page-level citations.
• Cross-Modal Financial Auditing (Pandas + Groq LLM): Reconciles tabular invoice line items against retrieved contract clauses at temperature=0 to prevent numerical hallucinations.
• Automated Leakage Quantification & Dispute Drafting: Calculates exact overcharged amounts (₹), flags violations, generates a ready-to-send vendor dispute email, and exports a 1-click Audit PDF Report.

🛠️ Tech Stack

• Retrieval & Embeddings: LangChain, FAISS (MMR), BM25 (rank_bm25), Hugging Face (all-MiniLM-L6-v2), PyPDF
• LLM & Data Processing: Groq API (openai/gpt-oss-120b), Pandas, Python
• UI & Reporting: Streamlit, FPDF2