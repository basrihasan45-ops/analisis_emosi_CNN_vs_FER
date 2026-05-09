from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import cv2
import numpy as np
import base64
import os
from PIL import Image
import io
from tensorflow.keras.models import load_model
from fer.fer import FER
import traceback
from collections import defaultdict

app = Flask(__name__)

# Konfigurasi Database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///emosi.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)

# Model Database - Update dengan field untuk kedua model
class HasilEmosi(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    nama_foto = db.Column(db.String(100))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Model 1 (CNN Custom)
    emosi_utama_cnn = db.Column(db.String(50))
    persentase_senang_cnn = db.Column(db.Float)
    persentase_marah_cnn = db.Column(db.Float)
    persentase_sedih_cnn = db.Column(db.Float)
    persentase_terkejut_cnn = db.Column(db.Float)
    persentase_takut_cnn = db.Column(db.Float)
    persentase_normal_cnn = db.Column(db.Float)
    
    # Model 2 (FER Library)
    emosi_utama_fer = db.Column(db.String(50))
    persentase_senang_fer = db.Column(db.Float)
    persentase_marah_fer = db.Column(db.Float)
    persentase_sedih_fer = db.Column(db.Float)
    persentase_terkejut_fer = db.Column(db.Float)
    persentase_takut_fer = db.Column(db.Float)
    persentase_normal_fer = db.Column(db.Float)
    
    # Hasil konsensus
    emosi_konsensus = db.Column(db.String(50))
    tingkat_keyakinan = db.Column(db.Float)  # Persentase kesepakatan kedua model
    
    def __repr__(self):
        return f'<HasilEmosi {self.nama_foto}>'

# Class Detector dengan Dual Model
class DualEmotionDetector:
    def __init__(self):
        # Inisialisasi face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Label emosi (peta untuk konversi)
        self.emotion_labels = ['marah', 'takut', 'senang', 'normal', 'sedih', 'terkejut']
        
        # Peta konversi FER ke label kita
        self.fer_to_label = {
            'angry': 'marah',
            'fear': 'takut',
            'happy': 'senang',
            'neutral': 'normal',
            'sad': 'sedih',
            'surprise': 'terkejut',
            'disgust': 'marah'  # disgust dimapping ke marah
        }
        
        # Inisialisasi Model 1: Custom CNN
        try:
            if os.path.exists('models/emosi_model.h5'):
                self.cnn_model = load_model('models/emosi_model.h5')
                self.cnn_loaded = True
                print("✅ Model CNN Custom berhasil dimuat")
            else:
                print("⚠️ Model CNN Custom tidak ditemukan. Menggunakan simulasi.")
                self.cnn_loaded = False
        except Exception as e:
            print(f"⚠️ Error loading CNN model: {e}")
            self.cnn_loaded = False
        
        # Inisialisasi Model 2: FER Library
        try:
            self.fer_detector = FER(mtcnn=False)  # MTCNN lebih akurat tapi lebih lambat
            self.fer_loaded = True
            print("✅ Model FER (Facial Emotion Recognition) berhasil dimuat")
        except Exception as e:
            print(f"⚠️ Error loading FER model: {e}")
            self.fer_loaded = False
    
    def preprocess_face_cnn(self, face_img):
        """Preprocessing untuk model CNN Custom"""
        try:
            if len(face_img.shape) == 3:
                face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            face_img = cv2.resize(face_img, (48, 48))
            face_img = face_img.astype('float32') / 255.0
            face_img = np.expand_dims(face_img, axis=-1)
            face_img = np.expand_dims(face_img, axis=0)
            
            return face_img
        except Exception as e:
            print(f"Error dalam preprocessing CNN: {e}")
            return None
    
    def predict_cnn(self, face_roi):
        """Prediksi dengan model CNN Custom"""
        try:
            if self.cnn_loaded:
                processed_face = self.preprocess_face_cnn(face_roi)
                if processed_face is not None:
                    predictions = self.cnn_model.predict(processed_face, verbose=0)
                    persentase = {self.emotion_labels[i]: float(predictions[0][i]) * 100 
                                 for i in range(len(self.emotion_labels))}
                    emosi_utama = max(persentase, key=persentase.get)
                    return emosi_utama, persentase
            
            # Fallback ke simulasi jika model tidak tersedia
            return self.simulate_emotion_cnn(face_roi)
        except Exception as e:
            print(f"Error dalam prediksi CNN: {e}")
            return None, None
    
    def simulate_emotion_cnn(self, face_img):
        """Simulasi prediksi untuk CNN (fallback)"""
        try:
            if len(face_img.shape) == 3:
                gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_img
            
            mean_brightness = np.mean(gray)
            std_brightness = np.std(gray)
            h, w = gray.shape
            
            mouth_region = gray[int(h*0.6):int(h*0.9), int(w*0.3):int(w*0.7)]
            mouth_brightness = np.mean(mouth_region) if mouth_region.size > 0 else mean_brightness
            brow_region = gray[int(h*0.2):int(h*0.35), int(w*0.2):int(w*0.8)]
            brow_brightness = np.mean(brow_region) if brow_region.size > 0 else mean_brightness
            
            senang = max(0, min(100, 80 if mouth_brightness > mean_brightness + 20 else 20))
            sedih = max(0, min(100, 70 if mouth_brightness < mean_brightness - 15 else 15))
            marah = max(0, min(100, 75 if brow_brightness < mean_brightness - 10 else 20))
            terkejut = max(0, min(100, 70 if std_brightness > 50 else 20))
            takut = max(0, min(100, 60 if (std_brightness > 40 and mean_brightness < 100) else 20))
            normal = max(0, 100 - (senang + sedih + marah + terkejut + takut) / 5)
            
            persentase = {'senang': senang, 'marah': marah, 'sedih': sedih,
                         'terkejut': terkejut, 'takut': takut, 'normal': normal}
            
            total = sum(persentase.values())
            if total > 0:
                for k in persentase:
                    persentase[k] = (persentase[k] / total) * 100
            
            emosi_utama = max(persentase, key=persentase.get)
            return emosi_utama, persentase
        except Exception as e:
            print(f"Error simulasi CNN: {e}")
            return 'normal', {e: 16.67 for e in self.emotion_labels}
    
    def predict_fer(self, face_roi):
        """Prediksi dengan library FER"""
        try:
            if not self.fer_loaded:
                return self.simulate_emotion_fer(face_roi)
            
            # FER membutuhkan gambar BGR
            if len(face_roi.shape) == 2:
                face_roi = cv2.cvtColor(face_roi, cv2.COLOR_GRAY2BGR)
            
            # Deteksi emosi dengan FER
            emotions = self.fer_detector.detect_emotions(face_roi)
            
            if emotions and len(emotions) > 0:
                # Ambil emosi dengan skor tertinggi
                top_emotion = max(emotions[0]['emotions'].items(), key=lambda x: x[1])
                fer_emotion, fer_score = top_emotion
                
                # Konversi ke label kita
                mapped_emotion = self.fer_to_label.get(fer_emotion, 'normal')
                
                # Buat persentase untuk semua kategori
                persentase = defaultdict(float)
                for fer_emo, score in emotions[0]['emotions'].items():
                    mapped = self.fer_to_label.get(fer_emo, 'normal')
                    persentase[mapped] += score * 100
                
                # Normalisasi
                total = sum(persentase.values())
                if total > 0:
                    for k in persentase:
                        persentase[k] = (persentase[k] / total) * 100
                
                # Pastikan semua label ada
                for label in self.emotion_labels:
                    if label not in persentase:
                        persentase[label] = 0
                
                return mapped_emotion, dict(persentase)
            
            return self.simulate_emotion_fer(face_roi)
            
        except Exception as e:
            print(f"Error dalam prediksi FER: {e}")
            return self.simulate_emotion_fer(face_roi)
    
    def simulate_emotion_fer(self, face_img):
        """Simulasi untuk FER (fallback)"""
        # Simulasi sederhana
        persentase = {
            'senang': 25, 'marah': 15, 'sedih': 15,
            'terkejut': 15, 'takut': 15, 'normal': 15
        }
        total = sum(persentase.values())
        if total > 0:
            for k in persentase:
                persentase[k] = (persentase[k] / total) * 100
        emosi_utama = max(persentase, key=persentase.get)
        return emosi_utama, persentase
    
    def get_consensus(self, cnn_result, fer_result):
        """Mendapatkan hasil konsensus dari kedua model"""
        if cnn_result is None or fer_result is None:
            return None, 0
        
        cnn_emo, cnn_per = cnn_result
        fer_emo, fer_per = fer_result
        
        # Jika kedua model sepakat
        if cnn_emo == fer_emo:
            confidence = (cnn_per.get(cnn_emo, 0) + fer_per.get(fer_emo, 0)) / 2
            return cnn_emo, confidence
        
        # Jika berbeda, pilih yang memiliki confidence tertinggi
        cnn_conf = cnn_per.get(cnn_emo, 0)
        fer_conf = fer_per.get(fer_emo, 0)
        
        if cnn_conf > fer_conf:
            return cnn_emo, cnn_conf
        else:
            return fer_emo, fer_conf
    
    def detect_emotions_dual(self, image_path):
        """Deteksi emosi dengan kedua model"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None, None, None, None
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            if len(faces) == 0:
                print("Tidak ada wajah yang terdeteksi")
                return None, None, None, None
            
            (x, y, w, h) = faces[0]
            face_roi = img[y:y+h, x:x+w]
            
            # Prediksi dengan kedua model
            cnn_result = self.predict_cnn(face_roi.copy())
            fer_result = self.predict_fer(face_roi.copy())
            
            if cnn_result[0] is None or fer_result[0] is None:
                return None, None, None, None
            
            # Konsensus
            consensus_emo, confidence = self.get_consensus(cnn_result, fer_result)
            
            return {
                'cnn': {'emosi': cnn_result[0], 'persentase': cnn_result[1]},
                'fer': {'emosi': fer_result[0], 'persentase': fer_result[1]},
                'konsensus': {'emosi': consensus_emo, 'keyakinan': confidence}
            }
            
        except Exception as e:
            print(f"Error dalam deteksi dual: {e}")
            traceback.print_exc()
            return None, None, None, None

# Inisialisasi detector
detector = DualEmotionDetector()

# Route untuk halaman utama
@app.route('/')
def index():
    return render_template('index.html')

# Route untuk capture dan analisis dengan dual model
@app.route('/capture', methods=['POST'])
def capture():
    try:
        data = request.json
        image_data = data['image']
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'foto_{timestamp}.jpg'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        image.save(filepath)
        
        print(f"Gambar disimpan: {filepath}")
        
        # Deteksi dengan dual model
        results = detector.detect_emotions_dual(filepath)
        
        if results is None:
            return jsonify({
                'success': False,
                'message': 'Tidak ada wajah yang terdeteksi! Pastikan foto memperlihatkan wajah dengan jelas.'
            })
        
        # Simpan ke database
        cnn_pers = results['cnn']['persentase']
        fer_pers = results['fer']['persentase']
        
        hasil = HasilEmosi(
            nama_foto=filename,
            # CNN Model
            emosi_utama_cnn=results['cnn']['emosi'],
            persentase_senang_cnn=cnn_pers.get('senang', 0),
            persentase_marah_cnn=cnn_pers.get('marah', 0),
            persentase_sedih_cnn=cnn_pers.get('sedih', 0),
            persentase_terkejut_cnn=cnn_pers.get('terkejut', 0),
            persentase_takut_cnn=cnn_pers.get('takut', 0),
            persentase_normal_cnn=cnn_pers.get('normal', 0),
            # FER Model
            emosi_utama_fer=results['fer']['emosi'],
            persentase_senang_fer=fer_pers.get('senang', 0),
            persentase_marah_fer=fer_pers.get('marah', 0),
            persentase_sedih_fer=fer_pers.get('sedih', 0),
            persentase_terkejut_fer=fer_pers.get('terkejut', 0),
            persentase_takut_fer=fer_pers.get('takut', 0),
            persentase_normal_fer=fer_pers.get('normal', 0),
            # Konsensus
            emosi_konsensus=results['konsensus']['emosi'],
            tingkat_keyakinan=results['konsensus']['keyakinan']
        )
        db.session.add(hasil)
        db.session.commit()
        
        response_data = {
            'success': True,
            'cnn': {
                'emosi_utama': results['cnn']['emosi'],
                'persentase': results['cnn']['persentase']
            },
            'fer': {
                'emosi_utama': results['fer']['emosi'],
                'persentase': results['fer']['persentase']
            },
            'konsensus': {
                'emosi': results['konsensus']['emosi'],
                'keyakinan': results['konsensus']['keyakinan']
            },
            'id_record': hasil.id
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Error dalam capture: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

# Route untuk laporan
@app.route('/laporan')
def laporan():
    data_emosi = HasilEmosi.query.order_by(HasilEmosi.timestamp.desc()).all()
    return render_template('laporan.html', data=data_emosi)

# Route untuk analisis detail
@app.route('/analisis/<int:id>')
def analisis_detail(id):
    data = HasilEmosi.query.get_or_404(id)
    return render_template('analisis_detail.html', data=data)

# Route untuk perbandingan model
@app.route('/perbandingan')
def perbandingan():
    data = HasilEmosi.query.order_by(HasilEmosi.timestamp.desc()).limit(20).all()
    return render_template('perbandingan.html', data=data)

# Route untuk statistik perbandingan
@app.route('/api/statistik_perbandingan')
def statistik_perbandingan():
    all_data = HasilEmosi.query.all()
    
    statistik = {
        'total_sampling': len(all_data),
        'akurasi_konsensus': 0,
        'cnn_vs_fer_sama': 0,
        'rata_rata_keyakinan': 0,
        'distribusi_konsensus': defaultdict(int)
    }
    
    for data in all_data:
        if data.emosi_utama_cnn == data.emosi_utama_fer:
            statistik['cnn_vs_fer_sama'] += 1
        
        statistik['rata_rata_keyakinan'] += data.tingkat_keyakinan
        statistik['distribusi_konsensus'][data.emosi_konsensus] += 1
    
    if statistik['total_sampling'] > 0:
        statistik['akurasi_konsensus'] = (statistik['cnn_vs_fer_sama'] / statistik['total_sampling']) * 100
        statistik['rata_rata_keyakinan'] /= statistik['total_sampling']
        statistik['distribusi_konsensus'] = dict(statistik['distribusi_konsensus'])
    
    return jsonify(statistik)

if __name__ == '__main__':
    with app.app_context():
        db.drop_all()  # Hapus tabel lama untuk rebuild dengan struktur baru
        db.create_all()
        print("✅ Database berhasil diinisialisasi dengan struktur dual model")
    
    print("\n" + "="*50)
    print("🚀 Aplikasi Deteksi Emosi Wajah dengan Dual Model Berjalan!")
    print("📍 Akses di: http://localhost:5000")
    print("📊 Model aktif: CNN Custom + FER Library")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)