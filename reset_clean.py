# Buat file reset_clean.py
import os
import sqlite3

# Hapus database
db_path = 'emosi.db'
if os.path.exists(db_path):
    os.remove(db_path)
    print(f"✅ Database {db_path} dihapus")

# Hapus folder uploads
uploads_path = 'static/uploads'
if os.path.exists(uploads_path):
    for file in os.listdir(uploads_path):
        file_path = os.path.join(uploads_path, file)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception as e:
            print(f"Error hapus {file_path}: {e}")
    print(f"✅ Folder {uploads_path} dibersihkan")

print("✅ Siap untuk memulai ulang aplikasi")