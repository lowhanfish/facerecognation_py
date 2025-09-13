import face_recognition
import cv2
import os

# Path ke direktori sampel wajah
path_sampel = "sampel"

# Variabel untuk menyimpan data wajah sampel
daftar_wajah_sampel = []
nama_wajah_sampel = []

# Muat semua gambar sampel
print("Memuat wajah sampel...")
for nama_file in os.listdir(path_sampel):
    if nama_file.endswith((".jpg", ".jpeg", ".png")):
        path_gambar = os.path.join(path_sampel, nama_file)
        gambar_sampel = face_recognition.load_image_file(path_gambar)
        
        # Cari lokasi wajah dalam gambar sampel
        lokasi_wajah_sampel = face_recognition.face_locations(gambar_sampel)
        
        # Hanya gunakan gambar dengan satu wajah
        if len(lokasi_wajah_sampel) == 1:
            encoding_wajah_sampel = face_recognition.face_encodings(gambar_sampel, lokasi_wajah_sampel)[0]
            daftar_wajah_sampel.append(encoding_wajah_sampel)
            nama_wajah_sampel.append(os.path.splitext(nama_file)[0])
            print(f"Wajah sampel '{nama_wajah_sampel[-1]}' berhasil dimuat.")
        else:
            print(f"Peringatan: File '{nama_file}' tidak digunakan karena tidak memiliki satu wajah yang jelas.")

if not daftar_wajah_sampel:
    print("Tidak ada wajah sampel yang valid. Program berhenti.")
    exit()

# Buka kamera
video_capture = cv2.VideoCapture(0)

print("\nKamera aktif. Arahkan wajah Anda ke kamera...")

while True:
    # Ambil satu frame dari kamera
    ret, frame = video_capture.read()
    if not ret:
        break
        
    # Ubah frame ke ukuran yang lebih kecil untuk pemrosesan yang lebih cepat
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    
    # Konversi BGR (format OpenCV) ke RGB (format face_recognition)
    rgb_small_frame = small_frame[:, :, ::-1]
    
    # Deteksi wajah di frame saat ini
    lokasi_wajah_saat_ini = face_recognition.face_locations(rgb_small_frame)
    encoding_wajah_saat_ini = face_recognition.face_encodings(rgb_small_frame, lokasi_wajah_saat_ini)

    for (top, right, bottom, left), encoding_wajah in zip(lokasi_wajah_saat_ini, encoding_wajah_saat_ini):
        # Skalakan kembali lokasi wajah ke ukuran asli
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Bandingkan wajah yang terdeteksi dengan wajah sampel
        kecocokan = face_recognition.compare_faces(daftar_wajah_sampel, encoding_wajah)
        nama = "Tidak Dikenal"
        teks_status = "Sepertinya wajah tidak sesuai"
        warna_teks = (0, 0, 255)  # Merah

        # Jika ada kecocokan
        if True in kecocokan:
            nama = nama_wajah_sampel[kecocokan.index(True)]
            teks_status = "Proses absensi akan dilakukan"
            warna_teks = (0, 255, 0)  # Hijau
            
        # Gambar kotak di sekitar wajah yang terdeteksi
        cv2.rectangle(frame, (left, top), (right, bottom), warna_teks, 2)
        
        # Tambahkan teks status di bawah kotak
        cv2.putText(frame, teks_status, (left + 6, bottom + 25), cv2.FONT_HERSHEY_DUPLEX, 0.6, warna_teks, 1)

    # Tampilkan frame hasil
    cv2.imshow('Face Recognition', frame)

    # Keluar dari loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan resources
video_capture.release()
cv2.destroyAllWindows()