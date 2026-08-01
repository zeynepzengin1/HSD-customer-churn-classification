# Müşteri Ayrılma Tahmini - Temel Makine Öğrenmesi Akışı

Bu proje, müşteri churn tahmini için temel bir makine öğrenmesi akışını gösterir. Veri seti otomatik olarak oluşturulur, eksik değer kontrolü yapılır, kategorik değişkenler sayısal forma dönüştürülür, yeni öznitelikler eklenir, train/validation/test ayrımı yapılır ve iki farklı sınıflandırma modeli karşılaştırılır.

## İçerik
- Veri oluşturma ve yükleme
- Eksik değer kontrolü ve doldurma
- One-Hot Encoding ile kategorik dönüşüm
- Ölçekleme ve yeni öznitelik üretimi
- Train / Validation / Test ayrımı
- Logistic Regression ve KNN modellerinin karşılaştırılması

## Kurulum
```bash
pip install -r requirements.txt
```

## Çalıştırma
```bash
python src/customer_churn_assignment.py
```

## Kısa Sonuç Yorumu
Proje, sınıflandırma metrikleriyle iki modelin validation sonuçlarını karşılaştırır ve en iyi performans gösteren modeli test verisi üzerinde değerlendirir. Sonuçlar, basit ve anlaşılır bir ML akışının nasıl uygulanacağını göstermeyi amaçlamaktadır.
