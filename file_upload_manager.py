# =====================================================
# DESC: Modul untuk upload & menyimpan data CSV
# =====================================================

import os
import pandas as pd

def upload_and_append(file_path: str):
    """
    Simpan file CSV ke folder uploads dan return ringkasan.
    Tidak pakai database sama sekali.
    """

    try:
        # --- Baca CSV ---
        df = pd.read_csv(file_path)
        required_cols = [ "sale_date", "invoice_id", "customer_name", "customer_city",
                         "product_name", "category", "quantity", "price_per_unit", "total" ]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            return {"error": f"Kolom berikut hilang di CSV: {', '.join(missing_cols)}"}

        # --- Hitung ringkasan ---
        df["total"] = df["quantity"] * df["price_per_unit"]
        total_sales = df["total"].sum()
        transactions_added = len(df)

        # --- Simpan file ke uploads/ (backup) ---
        os.makedirs("uploads", exist_ok=True)
        filename = os.path.basename(file_path)
        backup_path = os.path.join("uploads", filename)
        df.to_csv(backup_path, index=False)

        return {
            "upload_month": df["sale_date"].astype(str).iloc[0][:7],
            "transactions_added": transactions_added,
            "total_sales_amount": total_sales,
            "backup_file": backup_path
        }

    except Exception as e:
        return {"error": f"Gagal memproses file: {e}"}