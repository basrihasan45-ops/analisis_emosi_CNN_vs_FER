from app import app, db, HasilEmosi
from datetime import datetime
import random

with app.app_context():
    # Hapus semua data
    db.session.query(HasilEmosi).delete()
    
    # Buat data sample
    emotions = ['senang', 'marah', 'sedih', 'terkejut', 'takut', 'normal']
    
    for i in range(10):
        cnn_emo = random.choice(emotions)
        fer_emo = random.choice(emotions)
        consensus = cnn_emo if random.random() > 0.3 else fer_emo
        
        data = HasilEmosi(
            nama_foto=f'sample_{i}.jpg',
            timestamp=datetime.now(),
            emosi_utama_cnn=cnn_emo,
            persentase_senang_cnn=random.uniform(0, 30),
            persentase_marah_cnn=random.uniform(0, 30),
            persentase_sedih_cnn=random.uniform(0, 30),
            persentase_terkejut_cnn=random.uniform(0, 30),
            persentase_takut_cnn=random.uniform(0, 30),
            persentase_normal_cnn=random.uniform(0, 30),
            emosi_utama_fer=fer_emo,
            persentase_senang_fer=random.uniform(0, 30),
            persentase_marah_fer=random.uniform(0, 30),
            persentase_sedih_fer=random.uniform(0, 30),
            persentase_terkejut_fer=random.uniform(0, 30),
            persentase_takut_fer=random.uniform(0, 30),
            persentase_normal_fer=random.uniform(0, 30),
            emosi_konsensus=consensus,
            tingkat_keyakinan=random.uniform(50, 95)
        )
        db.session.add(data)
    
    db.session.commit()
    print("✅ Data sample berhasil ditambahkan")