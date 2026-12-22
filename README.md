# Telecom Customer Churn Analysis & Prediction

Bu proje, telekomünikasyon sektöründeki müşteri kaybını (**churn**) tahmin etmek, müşteri kayıp nedenlerini (**churn category**) sınıflandırmak, müşteri bazlı aylık geliri (**regression**) modellemek ve müşterileri kullanım alışkanlıklarına göre segmentlere ayırmak (**clustering**) için geliştirilmiş uçtan uca bir makine öğrenmesi çalışmasıdır.

---

## İçindekiler

- [Veri Seti](#veri-seti)
- [Veri Ön İşleme ve Özellik Mühendisliği](#veri-ön-i̇şleme-ve-özellik-mühendisliği)
- [Modelleme ve Sonuçlar](#modelleme-ve-sonuçlar)
  - [1. İkili Sınıflandırma (Customer Churn Prediction)](#1-i̇kili-sınıflandırma-customer-churn-prediction)
  - [2. Çok Sınıflı Sınıflandırma (Churn Category Prediction)](#2-çok-sınıflı-sınıflandırma-churn-category-prediction)
  - [3. Gelir Tahmini (Total Revenue Regression)](#3-gelir-tahmini-total-revenue-regression)
  - [4. Müşteri Segmentasyonu (K-Means Clustering)](#4-müşteri-segmentasyonu-k-means-clustering)
- [Kullanılan Teknolojiler](#kullanılan-teknolojiler)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)

---

## Veri Seti

Çalışmada iki adet veri seti kullanılmıştır:

- **`telecom_customer_churn.csv`**: 7.043 müşteri kaydı ve 38 sütundan oluşmaktadır. Demografik bilgiler, abonelik detayları, fatura/ödeme yöntemleri ve müşteri durumunu içerir.
  - `Stayed`: 4.720
  - `Churned`: 1.869
  - `Joined`: 454 (Yeni katılan müşteriler — tahmin üretilen *production* verisi olarak ayrılmıştır)
- **`telecom_zipcode_population.csv`**: 1.671 posta koduna (`Zip Code`) ait nüfus (`Population`) bilgilerini içerir.

---

## Veri Ön İşleme ve Özellik Mühendisliği

1. **Veri Sızıntısını (Data Leakage) Önleme**:
   - Kümülatif tutar sütunları (`Total Charges`, `Total Refunds`, `Total Extra Data Charges`, `Total Long Distance Charges`, `Total Revenue`), `Tenure in Months` değerine bölünerek aylık ortalamalara dönüştürülmüş ve ardından `Tenure in Months` sütunu veri setinden çıkarılmıştır.
2. **Eksik Veri Yönetimi**:
   - `Offer` eksik değerleri `'No Offer'` ile doldurulmuştur.
   - Telefon/internet hizmeti almayan müşteriler için ilgili kategorik sütunlar `'Not Applicable'`, sayısal kullanım sütunları (`Avg Monthly Long Distance Charges`, `Avg Monthly GB Download`) ise `0` ile doldurulmuştur.
3. **Coğrafi ve Demografik Özellikler**:
   - `Zip Code` üzerinden nüfus verisi (`Population`) birleştirilmiştir.
   - En yoğun şehirler için ikili (binary) bayrak sütunları oluşturulmuştur (`is Los Angeles`, `is San Diego`, `is San Jose`, `is Sacramento`, `is San Francisco`, `is Fresno`, `is Long Beach`, `is Oakland`, `is Escondido`, `is Stockton`).
   - `Zip Code`, `Latitude`, `Longitude` ve `City` sütunları çıkarılmıştır.
4. **Kodlama (Encoding) ve Ölçekleme**:
   - İkili ve sıralı değişkenler (`Gender`, `Married`, `Phone Service`, `Internet Service`, `Internet Type`, `Contract`, `Paperless Billing`) sayısal formata dönüştürülmüştür.
   - Kategorik değişkenlere One-Hot Encoding uygulanarak toplam **65 özellik** elde edilmiştir.
   - Mesafe ve doğrusal tabanlı modeller için eğitim setinde aykırı değer temizliği (`Number of Referrals < 11`, `Number of Dependents < 4`, `Total Extra Data Charges < 20`) ve `MinMaxScaler` uygulanmıştır.
5. **Eğitim / Test Ayrımı**:
   - `Stayed` ve `Churned` sınıflarından oluşan 6.589 kayıt %70 eğitim (4.612) ve %30 test (1.977) olarak ayrılmıştır (`random_state=42`).

---

## Modelleme ve Sonuçlar

### 1. İkili Sınıflandırma (Customer Churn Prediction)

Hedef değişken `Customer Status` (`Churned` vs. `Stayed`) için değerlendirme metriği olarak **`Churned` sınıfı F1-Score** kullanılmıştır:

| Model | Test F1-Score (`Churned`) | Notlar |
| :--- | :---: | :--- |
| **LightGBM (Top 35 Özellik)** | **0.7540** | En yüksek performans (Train F1: 0.8080) |
| LightGBM (65 Özellik) | 0.7477 | `max_depth=4` |
| XGBoost | 0.7446 | `max_depth=3`, `enable_categorical=True` |
| Logistic Regression | 0.7279 | Accuracy: 0.85 |
| Decision Tree | 0.7065 | `max_depth=3` |
| Random Forest | 0.6827 | `max_depth=7` |
| K-Nearest Neighbors (KNN) | 0.6406 | En iyi sonuç `k=9` ile |

- **Öne Çıkan Özellikler**: `Number of Referrals`, `Population`, `Age`, `Monthly Charge`, `Contract`.
- En başarılı model olan **LightGBM (Top 35)** ile `Joined` durumundaki 454 yeni müşteri için churn tahminleri üretilip `joined_customers_predictions.csv` dosyasına aktarılmıştır.

---

### 2. Çok Sınıflı Sınıflandırma (Churn Category Prediction)

Müşterilerin ayrılma nedenlerini (`Attitude`, `Competitor`, `Dissatisfaction`, `Price`, `Other`, `Stayed`) tahmin etmek için `LGBMClassifier(max_depth=4, objective='multiclass')` kullanılmıştır:

- **Accuracy**: `0.77`
- **Weighted Avg F1-Score**: `0.72`
- **Macro Avg F1-Score**: `0.27` (`Stayed` F1: `0.90`, `Competitor` F1: `0.52`)

---

### 3. Gelir Tahmini (Total Revenue Regression)

Ücretlendirme sütunları çıkarılarak kalan **59 özellik** ile aylık `Total Revenue` tahmini yapılmıştır:

| Model | MAE | RMSE |
| :--- | :---: | :---: |
| **LightGBM Regressor** (`max_depth=4`) | **2.72** | **4.34** |
| Linear Regression | 3.42 | 5.27 |

---

### 4. Müşteri Segmentasyonu (K-Means Clustering)

`Age`, `Avg Monthly GB Download` ve `Monthly Charge` özellikleri `MinMaxScaler` ile ölçeklenerek Elbow Method ile optimum küme sayısı `k=3` olarak belirlenmiştir:

- **Silhouette Score**: `0.4080`

| Küme | Müşteri Sayısı | Ort. Yaş | Ort. Aylık İndirme (GB) | Ort. Aylık Ücret | Profil Özeti |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cluster 0** | 1.390 | 26.9 | 53.8 | 76.07 | Genç & Yüksek Veri Tüketimi |
| **Cluster 1** | 3.362 | 56.9 | 17.2 | 83.20 | İleri Yaş & Yüksek Fatura |
| **Cluster 2** | 2.291 | 43.1 | 5.3 | 27.26 | Orta Yaş & Düşük Kullanım / Ekonomik |

---

## Kullanılan Teknolojiler

- **Python 3**
- **Veri İşleme & Görselleştirme**: `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Makine Öğrenmesi**: `scikit-learn`, `lightgbm`, `xgboost`

---

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/yusufisa05/telecom-customer-churn.git
cd telecom-customer-churn
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost jupyter
jupyter notebook own_customer_churn.ipynb
```

> **Not**: Notebook içerisindeki `data_dir` değişkenini kendi `telecom_customer_churn.csv` ve `telecom_zipcode_population.csv` dosyalarınızın bulunduğu klasör yoluna göre güncelleyiniz.
