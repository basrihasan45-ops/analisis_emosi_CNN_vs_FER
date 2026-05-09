# Buat file reset_db.py
from app import app, db

with app.app_context():
    print("Menghapus database lama...")
    db.drop_all()
    print("Membuat database baru...")
    db.create_all()
    print("✅ Database berhasil direset!")