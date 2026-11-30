# Hafta 8 uygulama ve test notları

Bu paketin içeriğini proje köküne, src, tests ve sonuclar klasörleri birleşecek biçimde kopyalayın. Çalışmanın tabanı c90101b sürümüdür.

## Çalıştırılan kontroller

- `python src/hafta8_analiz.py` yedi modelin 8.690 kat dışı tahmini üzerinden yönlü hata çiftlerini ve veri seti doğruluklarını iki CSV dosyasına çıkarır. Yüzdelerin paydası gerçek sınıfın kayıt sayısıdır. Her matrisin satır toplamları ve sınıf duyarlılıkları doğrulanır.
- `python -m unittest discover -s tests -v` kaynak geçişi, boş seçim ve tam sessizlik için üç otomatik testi çalıştırır. Kaynak seçim testinde arayüz bileşenleri taklit edilir.
- CREMA-D örneği [1001_DFA_ANG_XX.wav](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1001_DFA_ANG_XX.wav), 16 kHz mono, 36.409 örnek. SHA-256: c6f94b2592487c7556bd86df7df6e8f4420d1b9c11414aeec9d8e5e640b51495. Kayıt arayüz ön işlemesinden geçti; 29.696 örnek kaldı ve modele girdi olarak bir adet 48.000 örneklik pencere hazırlandı. ANG, veri setinin öfke etiketidir.
- Streamlit AppTest ile model dosyalarının eksik olduğu durumda arayüzün kullanıcıya uyarı gösterdiği ve hata fırlatmadığı kontrol edildi.

## Kabul testini tekrarlama

7. haftanın Colab yedeğinden scaler.joblib, model_svm.joblib ve w2v_info.json dosyalarını w2v_exp_all/model altına koyun. Depodaki w2v_info.json, 3–9. katmanları seçer. Projenin requirements.txt bağımlılıklarını kurun.

1. Aynı kaydın iki ayrı iş parçacığındaki tahminlerini kontrol edin:
   `python src/hafta8_kabul.py w2v_exp_all/model 1001_DFA_ANG_XX.wav`
2. Arayüzü açın:
   `streamlit run src/app.py -- --w2v_dir w2v_exp_all/model --feat_info w2v_exp_all/model/w2v_info.json`
3. Tarayıcıda örnek dosyayı seçin ve tahmini kaydedin. Ardından Mikrofon seçeneğine geçip tarayıcıya mikrofon izni verin, konuşun ve ikinci tahmini kaydedin. Dosya seçeneğine dönüp aynı dosyayı yeniden deneyin. Her adımda etkin kaynaktan alınan sesi dinleyin; sınıfı, altı puanı ve varsa hatayı kaydedin.
4. Arayüzün çalışması ve tahminin etiketle uyuşması ayrı bulgulardır. Bu tek kayıt modelin genel doğruluğunu ölçmez.

## 30 Kasım 2026 kabul testi sonucu

7. hafta SVM ve StandardScaler dosyalarıyla, scikit-learn 1.6.1 ve wav2vec2-base kodlayıcısının 3–9. katmanları kullanıldı. Öfke etiketli 1001_DFA_ANG_XX.wav kaydı ayrı iş parçacıklarında iki kez çalıştırıldı. Her iki tahmin öfke oldu ve altı sınıf puanı tolerans içinde eşleşti. Öfke için normalize karar puanı 0,6669 oldu. SVM kalibre edilmiş olasılık üretmiyor.

Chromium üzerinden aynı Streamlit oturumunda dosya yükleme → sanal mikrofon kaydı → tekrar dosya yükleme sırasıyla denendi. Üç adımda da arayüz öfke sonucunu gösterdi. Sanal mikrofonun ses kaynağı aynı WAV dosyasıydı. Fiziksel mikrofonla canlı konuşma testi açık.
