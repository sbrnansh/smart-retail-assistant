# =====================================================
# DESC: Streamlit UI untuk Smart Retail Data Assistant (CSV-based, auto detect bulan)
# =====================================================

import os
import pandas as pd
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from datetime import datetime

# -----------------------------------------------------
# 1) PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(page_title="Smart Retail Data Assistant", page_icon="💼", layout="wide")
st.title("💼 Smart Retail Data Assistant")
st.caption("Chatbot AI untuk analisis bisnis UMKM: upload CSV bulanan, analisis penjualan, dan dapatkan insight otomatis.")

UPLOAD_DIR = "uploads"
MASTER_FILE = os.path.join(UPLOAD_DIR, "all_sales.csv")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# -----------------------------------------------------
# 2) SIDEBAR — SETTINGS & UPLOAD
# -----------------------------------------------------
with st.sidebar:
    st.subheader("⚙️ Pengaturan")
    google_api_key = st.text_input("Google AI API Key", type="password")
    reset_button = st.button("Reset Percakapan", help="Hapus riwayat chat & mulai ulang")

    st.markdown("---")
    st.subheader("📂 Upload Data Penjualan")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        if st.button("➕ Tambahkan ke Data"):
            tmp_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("📦 Memproses & menambahkan data ke file master..."):
                try:
                    df_new = pd.read_csv(tmp_path)
                    required_cols = [
                        "sale_date", "invoice_id", "customer_name", "customer_city",
                        "product_name", "category", "quantity", "price_per_unit", "total"
                    ]
                    missing_cols = [c for c in required_cols if c not in df_new.columns]
                    if missing_cols:
                        st.error(f"Kolom berikut hilang di CSV: {', '.join(missing_cols)}")
                    else:
                        # pastikan format tanggal benar
                        df_new["sale_date"] = pd.to_datetime(df_new["sale_date"], errors="coerce")
                        df_new["total"] = df_new["quantity"] * df_new["price_per_unit"]

                        # jika sudah ada file master, append
                        if os.path.exists(MASTER_FILE):
                            df_master = pd.read_csv(MASTER_FILE)
                            df_combined = pd.concat([df_master, df_new], ignore_index=True)
                        else:
                            df_combined = df_new

                        df_combined.to_csv(MASTER_FILE, index=False)

                        total_sales = df_new["total"].sum()
                        bulan_upload = df_new["sale_date"].dt.strftime("%B %Y").iloc[0]
                        st.success(f"✅ Upload sukses untuk bulan **{bulan_upload}**")
                        st.markdown(
                            f"""
                            **📊 Ringkasan Data Baru**
                            - 🧾 Jumlah transaksi ditambahkan: **{len(df_new)}**
                            - 💰 Total penjualan baru: **Rp {int(total_sales):,}**
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(f"📁 File tersimpan di: `{MASTER_FILE}`")
                except Exception as e:
                    st.error(f"Gagal memproses file: {e}")

    st.markdown("---")
    st.subheader("📊 Status Data Penjualan")
    if os.path.exists(MASTER_FILE):
        try:
            df = pd.read_csv(MASTER_FILE)
            total_tx = len(df)
            total_sales = (df["quantity"] * df["price_per_unit"]).sum()

            # deteksi bulan
            df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
            months = sorted(df["sale_date"].dt.strftime("%B %Y").unique())

            st.success("✅ Data aktif & siap digunakan.")
            st.write(f"📅 **Periode data:** {', '.join(months)}")
            st.write(f"🧾 **Total transaksi:** {total_tx:,}")
            st.write(f"💰 **Total penjualan:** Rp {int(total_sales):,}")
        except Exception as e:
            st.error(f"Error membaca data: {e}")
    else:
        st.info("📁 Belum ada data penjualan. Silakan upload CSV terlebih dahulu.")

# -----------------------------------------------------
# 3) AGENT & TOOLS
# -----------------------------------------------------
@tool
def analyze_csv(query: str) -> str:
    """Analisis file CSV master berdasarkan pertanyaan user."""
    if not os.path.exists(MASTER_FILE):
        return "Belum ada data CSV yang diunggah."

    df = pd.read_csv(MASTER_FILE)

    # --- Ambil informasi waktu (bulan & tahun) ---
    if "sale_date" in df.columns:
        df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
        bulan_tersedia = sorted(df["sale_date"].dt.strftime("%B %Y").unique())
        periode_info = f"Periode data penjualan mencakup: {', '.join(bulan_tersedia)}."
    else:
        periode_info = "Kolom sale_date tidak ditemukan."

    # --- Ringkasan umum ---
    total_tx = len(df)
    total_sales = (df["quantity"] * df["price_per_unit"]).sum()
    summary = (
        f"Dataset aktif berisi {total_tx} transaksi dengan total penjualan Rp {int(total_sales):,}. "
        f"{periode_info} Kolom yang tersedia: {', '.join(df.columns)}."
    )

    return f"{summary}\n\nPertanyaan user: {query}"

def build_system_prompt() -> str:
    return """
Kamu adalah AI Business Analyst untuk data penjualan toko.

🎯 TUJUAN:
Bantu user menganalisis data penjualan dari file CSV yang sudah diunggah. Berikan insight singkat dan praktis.

⚙️ KAPABILITAS:
- Menjawab pertanyaan terkait penjualan, pelanggan, dan produk.
- Menulis jawaban yang profesional, ramah, dan tidak terlalu panjang.
- Jika belum ada data, arahkan user untuk upload CSV terlebih dahulu.

🗣️ GAYA JAWABAN:
- Singkat, natural, dan langsung ke poin.
- Jika user hanya menyapa (“halo”, “hai”), cukup balas singkat seperti:
  > “Hai! Ada yang bisa saya bantu hari ini?”

📋 TUGAS UTAMA:
1. Jika belum tahu struktur data, gunakan tool `analyze_csv`.
2. Berdasarkan pertanyaan user, olah data CSV untuk menjawab pertanyaan tersebut.
3. Berikan insight bisnis singkat dan mudah dipahami.
"""

# -----------------------------------------------------
# 4) INIT AGENT (Fix untuk Streamlit Cloud)
# -----------------------------------------------------
# Prioritaskan API key dari Secrets (Cloud), lalu fallback ke sidebar
google_api_key = google_api_key or os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    st.warning("🔑 Masukkan Google API Key di sidebar atau set di Streamlit Secrets untuk memulai.")
    st.stop()

if ("agent" not in st.session_state) or (st.session_state.get("_key") != google_api_key):
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",  # aman di cloud
            google_api_key=google_api_key,
            temperature=0.2,
        )
        st.session_state.agent = create_react_agent(
            model=llm,
            tools=[analyze_csv],
            prompt=build_system_prompt(),
        )
        st.session_state._key = google_api_key
        st.session_state.pop("messages", None)
    except Exception as e:
        st.error(f"Konfigurasi LLM error: {e}")
        st.stop()


# -----------------------------------------------------
# 5) CHAT MEMORY & RESET
# -----------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if reset_button:
    st.session_state.pop("agent", None)
    st.session_state.pop("messages", None)
    st.rerun()

# -----------------------------------------------------
# 6) TAMPILKAN RIWAYAT CHAT
# -----------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------------------------------
# 7) INPUT & INFERENCE
# -----------------------------------------------------
prompt = st.chat_input("Ada yang bisa saya bantu?")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    lm_messages = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]

    try:
        with st.spinner("💬 Menjawab..."):
            response = st.session_state.agent.invoke({"messages": lm_messages})
        answer = response["messages"][-1].content if "messages" in response else "Maaf, aku belum bisa menjawab itu."
    except Exception as e:
        answer = f"Terjadi error: {e}"

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
