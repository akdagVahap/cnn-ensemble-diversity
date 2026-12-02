# Proje Rehberi: Her Üyenin Bilmesi Gerekenler

> Sunuma ve sonrasındaki sorulara hazırlık rehberi.
> **Bölüm A** herkes içindir. **Bölüm B–D** her üyenin kendi kısmına daha ayrıntılı girer. **Bölüm E** sunum planıdır.
> Buradaki tüm sayılar rapordan (`report/report_draft.md`) ve `results/` klasöründeki sonuç dosyalarından gelir.
> Bu, `project_guide.md` dosyasının Türkçe sürümüdür. Teknik terimlerin İngilizcesi parantez içinde verilmiştir, çünkü slaytlar ve rapor İngilizcedir.

**Ekip:** Üye 1: Abdulvahap Akdağ (modeller ve eğitim) · Üye 2: Akif Şenyiğit (doğruluk ve çeşitlilik) · Üye 3: Kerem Can Baş (çıkarım maliyeti, rapor ve slaytlar)

---

## Bölüm A: Herkesin bilmesi gerekenler

### A1. Bir dakikada proje

**Soru:** Aynı küçük CNN'in üç kopyasını *farklı* hatalar yapacak şekilde eğitip tahminlerinin ortalamasını alırsak, sonuç bunların herhangi birinden daha doğru olur mu? Ve bir model yerine üç model çalıştırmaya değer mi?

**Ne yaptık:**
- Tek bir küçük CNN mimarisini Fashion-MNIST üzerinde altı kez eğittik.
- **Ensemble A (seed'ler):** aynı tam eğitim seti üzerinde, her biri farklı bir rastgele seed'le eğitilmiş üç model.
- **Ensemble B (bootstrap):** her biri eğitim setinin farklı bir rastgele yeniden örneklemesi üzerinde eğitilmiş üç model.
- Her ensemble'ı, üç modelin tahmin ettiği olasılıkların ortalamasını alarak birleştirdik.
- Doğruluğu, modellerin ne sıklıkla anlaşmadığını, ensemble'ın hangi hataları düzelttiğini ya da yol açtığını ve çıkarımın (inference) ne kadar sürdüğünü ölçtük.

**Temel sayılar:**

| | Ensemble A (seed'ler) | Ensemble B (bootstrap) |
|---|---|---|
| Ensemble doğruluğu | **%93,10** | **%92,11** |
| En iyi üyesine göre kazanç | **+1,13** puan | **+0,59** puan |
| Üyeler arası ortalama uyuşmazlık | %6,94 | %7,36 |
| Tek modele göre çıkarım süresi | ×2,98 | ×2,96 |

**Cevaplar, birer cümleyle:**
- **RQ1 (Doğruluk):** Evet, iki ensemble de üyelerinin her birini geçiyor.
- **RQ2 (Çeşitlilik):** Ortalamayı işe yarar kılan şey çeşitliliktir, ama daha fazla çeşitlilik otomatik olarak daha iyi değildir. Bootstrap ensemble'ı daha çok uyuşmazlık gösterdi ama daha az kazandı, çünkü üyeleri tek tek daha zayıftı.
- **RQ3 (Maliyet):** Ensemble yaklaşık 3 kat uzun sürüyor. Doğruluk önemliyse seed ensemble'ı için buna değer, bootstrap ensemble'ı için değmez.

### A2. Temel kavramlar

**CNN (evrişimli sinir ağı, convolutional neural network).** Görüntüler için tasarlanmış bir sinir ağı.
- **Evrişim katmanı (convolution):** küçük filtreleri (burada 3×3 piksel) görüntü üzerinde kaydırır. Her filtre kenar ya da doku gibi bir deseni tanımayı öğrenir. 32 filtre, 32 "öznitelik haritası" (feature map) üretir.
- **ReLU:** negatif değerleri sıfıra çevirir. Bu doğrusal olmama (non-linearity), ağın karmaşık şekilleri öğrenmesini sağlar.
- **Max-pooling (2×2):** her 2×2 bloktaki en büyük değeri tutar; böylece görüntü boyutu yarıya iner (28→14→7). Ağı ucuzlatır ve küçük kaymalara karşı daha az hassas yapar.
- **Tam bağlantılı (dense) katman:** her girdiyi her çıktıya bağlar. Öznitelik haritalarını bir karara dönüştürür.
- **Softmax:** son 10 skoru (logit) toplamı 1 olan 10 olasılığa çevirir; her sınıf için bir olasılık.

**Eğitim (training).**
- **Kayıp (loss, çapraz entropi / cross-entropy):** tahmin edilen olasılıkların ne kadar yanlış olduğunu ölçer. Model doğru sınıfa yüksek olasılık verdiğinde düşüktür.
- **Optimizer (Adam):** her batch'ten sonra kaybı azaltmak için ağırlıkları biraz günceller.
- **Öğrenme oranı (learning rate, 0,001):** her güncelleme adımının büyüklüğü.
- **Batch (128 görüntü):** bir güncelleme için kullanılan görüntü sayısı.
- **Epoch:** eğitim setinin tamamı üzerinden bir tam geçiş. 10 epoch kullandık.

**Eğitim seti ve test seti.** Model yalnızca eğitim görüntülerinden (60.000) öğrenir. Test görüntüleri (10.000) eğitim sırasında hiç görülmez ve en sonda, doğruluğu ölçmek için bir kez kullanılır. Test seti üzerinde herhangi bir ayar yapsaydık, doğruluk sayılarımız olduğundan iyi görünürdü.

**Ensemble (topluluk).** Tahminleri birleştirilen birden fazla model. Yalnızca modeller *farklı* hatalar yaptığında işe yarar: bu durumda belirli bir görüntüde yanlış model, doğru olanlar tarafından çoğunlukla geçilir. Bütün modeller aynı hataları yaparsa, onları birleştirmek hiçbir şeyi değiştirmez.

**Rastgele seed (random seed).** Rastgele sayı üretecinin başlangıç sayısı. Eğitimimizde şunları belirler:
- ağın başlangıç ağırlıklarını;
- eğitim görüntülerinin batch'lere hangi sırayla karıştırılacağını.

Aynı seed, aynı veri ve aynı kod aynı modeli verir. Farklı bir seed biraz farklı bir model verir.

**Bootstrap örnekleme.** 60.000 eğitim görüntüsünden *yerine koyarak* (with replacement) 60.000 görüntü çekmek. Bazı görüntüler birkaç kez seçilir, bazıları hiç seçilmez. Ortalamada görüntülerin yaklaşık %63,2'si benzersizdir; geri kalanı tekrardır. (Matematiksel olarak 1 − 1/e ≈ 0,632.) Her bootstrap örneklemi biraz farklı bir veri setidir, dolayısıyla her model biraz farklı bir şey öğrenir.

**Aşırı öğrenme (overfitting).** Modelin genel desenleri öğrenmek yerine eğitim verisini ezberlemesi. Belirtisi: yüksek eğitim doğruluğu ama daha düşük test doğruluğu. Bootstrap modellerimiz bunu gösteriyor: %98,1 eğitim doğruluğu ama yalnızca %90,96 test doğruluğu; seed modellerinde bu değerler %96,3 ve %91,76. Aynı görüntüleri tekrar tekrar görmek ezberlemeyi kolaylaştırıyor.

### A3. Veri seti

- **Fashion-MNIST:** her biri 28×28 piksel olan 70.000 gri tonlamalı giysi görüntüsü.
- **Resmi ayrım:** 60.000 eğitim, 10.000 test; her sınıf için 1.000 test görüntüsü.
- **10 sınıf:** T-shirt/top, Trouser (pantolon), Pullover (kazak), Dress (elbise), Coat (mont), Sandal, Shirt (gömlek), Sneaker (spor ayakkabı), Bag (çanta), Ankle boot (bot).
- **Zor sınıflar:** Shirt, T-shirt/top, Pullover ve Coat 28×28 pikselde birbirine çok benzer. Hataların çoğu bunlar arasında olur; en zor sınıf Shirt'tür.
- **Normalizasyon:** piksel değerleri 0–1 aralığına ölçeklenir, sonra veri setinin kendi istatistikleriyle (ortalama 0,2860, standart sapma 0,3530) standartlaştırılır. Her model tam olarak aynı normalizasyonu kullanır.

### A4. Deney, baştan sona

1. Altı modeli Google Colab'da (Tesla T4 GPU) aynı mimari ve aynı eğitim ayarlarıyla **eğit**.
2. Her model için **kaydet**:
   - ağırlıklarını (`A1.pt` … `B3.pt`);
   - 10.000 test görüntüsünün tümü için tahmin ettiği olasılıkları (`probs_A1.npy` …, 10.000 × 10'luk bir tablo);
   - gerçek etiketleri (`test_labels.npy`).
3. **Doğruluğu ve çeşitliliği** yalnızca kaydedilen olasılıklardan analiz et; hiçbir modelin yeniden çalıştırılması gerekmez.
4. **Çıkarım süresini** ayrı ve sabit bir makinede (RTX 4060 GPU) ölç.
5. Raporu ve slaytları **yaz**.

**Ensemble A ve B karşılaştırması:**

| | Ensemble A | Ensemble B |
|---|---|---|
| Eğitim verisi | Üçü için de aynı tam 60.000 görüntü | Her biri için farklı bir bootstrap örneklemi |
| Değişen | Seed (0, 1, 2): başlangıç ağırlıkları ve karıştırma sırası | Yalnızca veri (bootstrap seed'leri 100, 101, 102) |
| Sabit olan | Veri, mimari, eğitim ayarları | Seed (0), mimari, eğitim ayarları |

B'nin seed'ini sabit tutmak, B modelleri arasındaki her farkın yalnızca veriden geldiği anlamına gelir.

**Ensemble nasıl karar verir (olasılık ortalaması).** Her test görüntüsü için:
1. Üç modelin her biri 10 olasılık üretir.
2. Bunların sınıf sınıf ortalamasını alırız.
3. Ortalaması en yüksek sınıf kazanır (argmax).

*Slaytlardaki örnek:* gerçek sınıf T-shirt.
- Model 1: Shirt 0,55, T-shirt 0,40; yanlış.
- Model 2: T-shirt 0,60, Shirt 0,30.
- Model 3: T-shirt 0,50, Shirt 0,45.
- Ortalama: T-shirt 0,50, Shirt 0,43; ensemble doğru.

**Kararlar neden önceden sabitlendi.** Herhangi bir eğitimden önce grup tüm seçimleri `SPEC.md` dosyasına yazdı: mimari, seed'ler, eğitim ayarları, metrikler, dosya formatları. Bu, sonuçları gördükten sonra deneyi ayarlamayı önler ve üçümüzün paralel çalışmasını sağladı. Bilerek **kapsam dışı** bırakılanlar:
- başka birleştirme yöntemleri (oylama, ağırlıklandırma);
- üçten fazla ya da az model;
- hiperparametre ayarlama;
- başka veri setleri ya da mimariler;
- eğitim süresi analizi.

### A5. Sonuçlar ve nasıl açıklanacakları

**Tablo 1: Doğruluk (test seti, %)**

| Model | A (seed'ler) | B (bootstrap) |
|---|---|---|
| Model 1 | 91,97 | 90,59 |
| Model 2 | 91,85 | 90,76 |
| Model 3 | 91,46 | 91,52 |
| Ortalama ± std | 91,76 ± 0,27 | 90,96 ± 0,50 |
| **Ensemble** | **93,10** | **92,11** |
| En iyi üyeye göre kazanç | +1,13 | +0,59 |
| Ortalama üyeye göre kazanç | +1,34 | +1,15 |

- "Puan" ya da "pp", *yüzde puan* demektir: %93,10 − %91,97 = 1,13 puan. Bu, 10.000 görüntüde 113 doğru tahmin daha demektir.
- İki kazancı da raporluyoruz:
  - **en iyi üyeye göre,** çünkü adil karşılaştırma budur: onun yerine sadece en iyi tek modeli seçemez miydik?
  - **ortalama üyeye göre,** çünkü tipik iyileşmeyi gösterir.

**Tablo 2: Çeşitlilik (10.000 test görüntüsünün yüzdesi)**

| Metrik | A | B |
|---|---|---|
| Ortalama ikili uyuşmazlık | 6,94 | 7,36 |
| 3'ü aynı / 2'ye 1 / hepsi farklı | 89,91 / 9,45 / 0,64 | 89,27 / 10,11 / 0,62 |
| 3'ü de yanlış | 4,05 | 4,54 |
| Ensemble'ın düzelttiği | 6,40 (640 görüntü) | 6,46 (646) |
| Ensemble'ın bozduğu | 2,85 (285) | 3,37 (337) |
| Net etki | +3,55 (+355) | +3,09 (+309) |

- **İkili uyuşmazlık (pairwise disagreement):** iki model için, farklı sınıf tahmin ettikleri görüntülerin oranı. Her ensemble'da 3 çift vardır; ortalamalarını veriyoruz.
- **Düzeltilen (corrected):** ensemble doğru, ama en az bir üye yanlıştı.
- **Bozulan (broken):** ensemble yanlış, ama en az bir üye doğruydu.
- **Net etki** = düzeltilen − bozulan.

**Asıl açıklama (A ve B).**
- İki ensemble da neredeyse aynı sayıda görüntüyü düzeltiyor: 640'a 646.
- B, 52 tane daha fazla *bozuyor* (337'ye 285).
- Bootstrap üyeleri daha zayıf, dolayısıyla iki yanlış üyenin tek doğru üyeyi geçmesi daha sık oluyor.
- Yani B'nin fazladan uyuşmazlığı kısmen "kötü" uyuşmazlık: işe yarar şekilde farklı modellerden değil, daha zayıf modellerden geliyor.
- Sonuç: **çeşitlilik yalnızca her üye doğru kalmaya devam ederse işe yarar.**

**Tavan.**
- A'da 405 (B'de 454) test görüntüsü üç üye için de yanlış. Ortalama bunları neredeyse hiç düzeltemez: A'da 0, B'de 2 tanesini kurtardı.
- Bunların yaklaşık %80'i Shirt, T-shirt/top, Pullover ve Coat'tan oluşuyor; yalnızca Shirt 405'in 153'ü.
- Dolayısıyla Ensemble A'nın ulaşabileceği en yüksek değer yaklaşık %95,95 (en az bir üyenin doğru bildiği görüntüler); ulaştığı değer %93,10.

**Sınıf bazında (en iyi tek model A1 → Ensemble A):**
- **En büyük kazançlar:** Pullover +4,3, Dress +4,1, T-shirt/top +3,2.
- **Shirt** en zor sınıf olarak kalıyor: %76,2'den %75,6'ya.

**Tablo 3–4: Maliyet (RTX 4060, tam test seti, batch 256)**

| | A | B |
|---|---|---|
| Tek model | 45,3 ms | 45,5 ms |
| Ensemble (3 model, art arda) | 134,7 ms | 134,9 ms |
| Çarpan | ×2,98 | ×2,96 |
| Görüntü başına ek süre | 0,0089 ms | 0,0089 ms |
| En iyi üyenin hatalarından giderilen pay | %14,1 (yaklaşık 7'de 1) | %7,0 |

**Karar.**
- **Ensemble A:** doğruluk hızdan daha önemliyse değer. En iyi modelin hatalarının yedide birini gideriyor ve donanımımızda ek süre mutlak olarak çok küçük.
- **Ensemble B:** gerekçelendirmesi zor. Aynı 3 kat maliyeti yarı kazanç için ödüyor ve en iyi tek seed modelinden (A1) yalnızca 0,14 puan daha iyi.
- **Hızın önemli olduğu durumlarda** (yüksek hacimli servis, küçük cihazlar) 3 kat maliyet önemlidir ve tek model daha iyi seçimdir.

### A6. Sınırlamalar ve hazırlanılacak sorular

**Sınırlamalar:**
- tek bir mimari;
- tek bir veri seti;
- tam olarak üç model;
- model başına tek eğitim çalıştırması, dolayısıyla anlamlılık testi yok;
- modeller art arda çalıştırıldı (sıralı çıkarım);
- süre tek bir makinede ölçüldü.

**Olası sorular ve kısa cevapları:**

- **Neden üç model, daha fazla değil?**
  Üç, çoğunluğun tek bir yanlış modeli geçebildiği en küçük sayıdır ve maliyet karşılaştırmasını basit tuttu. Ensemble boyutu bilerek kapsam dışı bırakıldı.
- **Neden çoğunluk oylaması yerine olasılık ortalaması?**
  Ortalama, yalnızca ilk tercihini değil, her modelin güvenini de kullanır. Kendinden emin doğru bir model, emin olmayan iki yanlış modeli geçebilir. Ayrıca üç modelin de farklı düşündüğü %0,6'lık durumları çözer; oylama bunu yapamaz.
- **1,13 puanlık kazanç anlamlı mı?**
  10.000 test görüntüsünde 113 doğru tahmin daha demek ve düzeltilen/bozulan sayıları bunu tutarlı biçimde açıklıyor. Ama her model bir kez eğitildi, bu yüzden istatistiksel anlamlılığı test etmedik. Özellikle A ile B arasındaki küçük farkı dikkatle yorumlamak gerekir.
- **Çarpan neden 3'ün biraz altında?**
  Bazı işler model sayısından bağımsız olarak çalıştırma başına bir kez yapılır: batch'ler üzerinde döngü, son argmax, sonuçların toplanması. Ortalama alma adımının kendisi neredeyse hiç maliyet getirmez.
- **Süre neden eğitimden farklı bir makinede ölçüldü?**
  Colab her oturumda farklı ve paylaşımlı GPU'lar verir, bu yüzden ölçümler gürültülü olurdu. Çıkarım süresi eğitilmiş ağırlıklara değil yalnızca mimariye bağlıdır; bu yüzden sabit bir yerel GPU kararlı ve adil sayılar verir.
- **B modellerinin eğitim doğruluğu neden daha yüksek ama test doğruluğu daha düşük?**
  Tekrarlanan görüntüler ve daha az benzersiz görüntü (yaklaşık %63) gördüler, dolayısıyla daha çok ezberlediler (aşırı öğrenme).
- **Neden hiperparametre ayarı yapılmadı?**
  Karşılaştırmayı adil ve basit tutmak için: her model aynı ayarları kullanıyor, böylece farklar yalnızca seed'den ya da veriden geliyor.
- **Ensemble daha hızlı çalışabilir mi?**
  Evet: üç model paralel çalıştırılabilir ya da birlikte batch'lenebilir. Bu kapsam dışıydı; biz basit sıralı durumu ölçtük.

---

## Bölüm B: Üye 1, Abdulvahap Akdağ (modeller ve eğitim)

### B1. CNN mimarisi (`model.py`)

| Katman | Çıktı boyutu | Parametre |
|---|---|---|
| Girdi görüntüsü | 1 × 28 × 28 | — |
| Conv 3×3, 32 filtre, padding 1 + ReLU | 32 × 28 × 28 | 1·32·9 + 32 = **320** |
| Max-pool 2×2 | 32 × 14 × 14 | 0 |
| Conv 3×3, 64 filtre, padding 1 + ReLU | 64 × 14 × 14 | 32·64·9 + 64 = **18.496** |
| Max-pool 2×2 | 64 × 7 × 7 | 0 |
| Flatten | 3.136 | 0 |
| Dense 128 + ReLU | 128 | 3.136·128 + 128 = **401.536** |
| Dense 10 (logit'ler) | 10 | 128·10 + 10 = **1.290** |
| **Toplam** | | **421.642** |

- **Padding 1,** her evrişimden sonra görüntü boyutunu aynı tutar.
- **Parametrelerin çoğu ilk dense katmandadır,** çünkü 3.136 özniteliğin tamamını 128 birime bağlar.
- **Softmax,** tahmin yaparken son katmandan sonra uygulanarak olasılıklar elde edilir.
- **Tek bir ortak `CNN` sınıfı vardır.** Hem eğitim hem de süre ölçümü onu import eder, böylece kaydedilen ağırlıklar her zaman modele uyar.

### B2. Veri hattı ve bootstrap örnekleme (`data.py`)

- Fashion-MNIST'i torchvision üzerinden, resmi 60k/10k ayrımıyla yükler.
- **Dönüşüm (transform):** her görüntüyü [0, 1] aralığında bir tensöre çevirir, sonra ortalama 0,2860 ve std 0,3530 ile normalize eder.
- **Test loader** `shuffle=False` kullanır; böylece kaydedilen tahminler 10.000 test görüntüsünün orijinal sırasını korur. Üye 2 buna güvenir, çünkü satırların etiketlerle eşleşmesi gerekir.
- **Bootstrap:** `make_bootstrap_indices`, kendi rastgele üretecini (100, 101 ya da 102 seed'iyle) kullanarak yerine koyarak 60.000 indeks çeker. İndeksler kaydedilir (`bootstrap_idx_B1.npy` …), böylece herkes tam olarak aynı eğitim setlerini yeniden oluşturabilir.
- **Eğitim loader'ı** kendi seed'li üretecini alır, böylece karıştırma sırası tekrarlanabilir.

### B3. Eğitim ve tekrarlanabilirlik (`train.py`, `config.py`, `train_colab.ipynb`)

- **`config.py`** tüm sabit ayarları tek yerde tutar: normalizasyon, Adam, öğrenme oranı 0,001, batch boyutu 128, 10 epoch ve her modelin seed'leri.
- **`set_seed`** Python'un `random`'ını, NumPy'ı ve PyTorch'u (CPU ve GPU) seed'ler; böylece bir modelin seed'i onun tüm rastgeleliğini kontrol eder.
- **Eğitim döngüsü:** her batch için çapraz entropi kaybını hesapla, geri yayılım (backpropagation) yap ve bir Adam adımı at. Kayıp ve doğruluk her epoch'tan sonra kaydedilir.
- **Eğitimden sonra:** model değerlendirme moduna alınır ve test seti üzerindeki softmax olasılıkları gradyan olmadan hesaplanır. Test seti yalnızca burada kullanılır.
- **`skip_existing`:** bir modelin çıktı dosyaları zaten varsa o model atlanır. Colab'da bu, bağlantı koptuğunda yalnızca o anda eğitilmekte olan modelin kaybedilmesi demektir.
- **Colab notebook'u:** Google Drive'ı bağlar, repoyu klonlar, GPU'yu ve PyTorch sürümünü yazdırır, altı modelin hepsini doğrudan Drive'a eğitir, eğitim eğrilerini çizer ve beklenen her dosyanın doğru boyutta var olduğunu kontrol eder.
- **`smoke_test.py`:** dosya isimlerini, boyutları, olasılıkların toplamının 1 olduğunu ve kaydedilen bir modelin geri yüklenebildiğini kontrol eden kısa, tek epoch'luk yerel bir çalıştırma.

### B4. Diğer üyelere teslim edilen çıktılar

| Dosya | İçerik | Kullanan |
|---|---|---|
| `A1.pt` … `B3.pt` | Eğitilmiş ağırlıklar (`state_dict`) | Üye 3 (süre ölçümü) |
| `probs_A1.npy` … `probs_B3.npy` | 10.000 × 10 float32 olasılık, test sırasında | Üye 2 (analiz) |
| `test_labels.npy` | 10.000 gerçek etiket | Üye 2 |
| `bootstrap_idx_B1.npy` … | Her bootstrap örneklemi için 60.000 indeks | Tekrarlanabilirlik |
| `training_history.json`, `training_curves.png` | Epoch başına kayıp ve doğruluk, ortam bilgisi | Rapor (Yöntem bölümü) |

**Formatlarda neden önceden anlaşıldı:** Üye 2 ve Üye 3, eğitim bitmeden bu isimleri ve boyutları kullanarak kodlarını yazabildi.

**Akılda tutulacak sayılar:**
- T4'te her modelin eğitimi yaklaşık 2 dakika sürdü;
- son eğitim doğruluğu: %96,2–96,4 (A) ve %98,1–98,2 (B);
- test doğruluğu: %90,59–91,97.

---

## Bölüm C: Üye 2, Akif Şenyiğit (doğruluk ve çeşitlilik, RQ1–RQ2)

Bunların hepsi `analysis/analyze_ensembles.py` içinde, kaydedilen olasılık dosyalarından hesaplanır. Hiçbir modelin çalıştırılması gerekmez.

### C1. Doğruluk metrikleri

- **Üye doğruluğu:** üyenin argmax'ının gerçek etikete eşit olduğu test görüntülerinin oranı.
- **Ensemble doğruluğu:** aynısı, ortalaması alınmış olasılıklarla.
- **Üyelerin ortalaması ± std:** *örneklem* standart sapmasını (n − 1'e bölerek) kullanır, çünkü 3 model, eğitebileceğimiz tüm modellerden bir örneklemdir.
- **En iyi üyeye göre kazanç:** dürüst karşılaştırma; ensemble'ın sadece en iyi modeli seçmekten daha iyi olup olmadığını sorar.
- **Ortalama üyeye göre kazanç:** rastgele seçilmiş bir üyeye göre tipik iyileşme.

Sayılar: A %93,10 (+1,13 / +1,34); B %92,11 (+0,59 / +1,15).

### C2. Uyuşmazlık metrikleri

- **İkili uyuşmazlık:** 1–2, 1–3 ve 2–3 numaralı model çiftleri için, farklı sınıf tahmin edilen görüntülerin oranı.
  - A: 6,74 / 6,86 / 7,22, ortalama **%6,94**.
  - B: 7,83 / 7,47 / 6,78, ortalama **%7,36**.
- **Uzlaşma dağılımı:** her görüntüde ya 3'ü aynı fikirde, ya tam olarak 2'si aynı fikirde, ya da 3'ü de farklı.
  - A: 89,91 / 9,45 / 0,64.
  - B: 89,27 / 10,11 / 0,62.
- **Nasıl okunur:** görüntülerin yaklaşık %90'ı "kolay" (herkes aynı fikirde). Ensemble sonucu yalnızca kalan ~%10'luk kısımda değiştirebilir.

### C3. Hata analizi, örnek senaryolarla

Bir test görüntüsü için her üye ve ensemble için ✓/✗ yazın:

| Üyeler | Ensemble | Sayıldığı yer |
|---|---|---|
| ✓ ✓ ✓ | ✓ | (hiçbiri: hepsi doğru) |
| ✓ ✗ ✓ | ✓ | **Düzeltilen** (bir üye yanlıştı, ensemble doğru) |
| ✓ ✗ ✗ | ✗ | **Bozulan** (bir üye doğruydu, ensemble yanlış) |
| ✗ ✗ ✗ | ✗ | **Hepsi yanlış** (hiçbir ortalama yardım edemez) |

- A: 640 düzeltilen, 285 bozulan, **net +355**; 405 hepsi yanlış.
- B: 646 düzeltilen, 337 bozulan, **net +309**; 454 hepsi yanlış.
- Düzeltilen/bozulan oranı: 2,25 : 1 (A) ve 1,92 : 1 (B).
- **Nadir istisna:** B'de ortalama, "hepsi yanlış" olan bir görüntüyü iki kez kurtardı. Her üyenin ilk tahmini yanlıştı, ama gerçek sınıf üçü için de güçlü bir ikinci tercihti; bu yüzden ortalamadan sonra kazandı.

### C4. Grafikler ve sınıf bazında sonuçlar

- **`rq2_disagreement_vs_gain.png`:** her ensemble'ın ortalama uyuşmazlığını doğruluk kazancının yanında gösterir. B'nin daha çeşitli olduğu halde daha az kazandığını gösterir.
- **`rq2_corrected_vs_broken.png`:** A ve B için düzeltilen ve bozulan sayıları. Farkın bozulan durumlarda olduğunu gösterir.
- **`rq2_confusion_matrices.png`:** A1 ve Ensemble A için karışıklık matrisleri (confusion matrix).
  - Karışıklık matrisinde her satır gerçek bir sınıf, her sütun tahmin edilen bir sınıftır; köşegen doğru tahminleri tutar.
  - Ensemble, A1'in karışıklıklarını azaltır; örneğin T-shirt→Shirt 92'den 62'ye, Pullover→Coat 65'ten 37'ye düşer.
  - Sınıf kazançları: Pullover +4,3, Dress +4,1, T-shirt/top +3,2. Shirt en zor sınıf olarak kalır (%76,2 → %75,6).

---

## Bölüm D: Üye 3, Kerem Can Baş (çıkarım maliyeti, RQ3, rapor)

### D1. Süreyi doğru ölçmek (`benchmark/benchmark_latency.py`, `docs/timing_protocol.md`)

- **Ölçülen:** 10.000 görüntülük test setinin tamamını tek bir modelle ve üç modelli ensemble'la (üç ileri geçiş ve ortalama) sınıflandırmak. İkisi de *aynı kodu* kullanır; tek model aslında "tek kişilik bir ensemble"dir, bu yüzden karşılaştırma adildir.
- **Ölçülmeyen:** modelleri yüklemek ve test görüntülerini GPU'ya taşımak. Bunlar ölçüm başlamadan önce yüklenir, çünkü bu maliyetler ikisi için de aynıdır ve çıkarımın parçası değildir.
- **Isınma (warm-up, ölçülmeyen 5 çalıştırma):** ilk çalıştırmalar daha yavaştır, çünkü GPU başlatılır, algoritmalar seçilir ve önbellekler dolar.
- **20 ölçülen tekrar:** ortalama ± std veriyoruz. Std çok küçük (1 ms'nin altında), yani ölçüm kararlı.
- **GPU senkronizasyonu:** GPU işi asenkron çalışır. Zamanlayıcıyı durdurmadan önce GPU'nun bitirmesini beklemeseydik, yalnızca işin *kuyruğa eklenme* süresini ölçmüş olurduk.
- **Gradyansız değerlendirme modu:** bir model çıkarım için böyle kullanılır.
- **Her ölçüm için aynı makine, aynı oturum, batch boyutu 256.**
- **Eğitilmemiş ağırlıklar, eğitilmiş olanlarla aynı sürede çalışır:** bir CNN, ağırlıkları ne olursa olsun aynı miktarda hesap yapar. Benchmark'ın eğitim bitmeden hazırlanabilmesinin nedeni budur; son ölçüm eğitilmiş modellerle yapıldı.

### D2. Süre sonuçları

| | A | B |
|---|---|---|
| Tek model | 45,25 ± 0,50 ms | 45,53 ± 0,58 ms |
| Ensemble | 134,67 ± 0,99 ms | 134,92 ± 0,38 ms |
| Çarpan | 2,98× | 2,96× |
| Görüntü başına: tek model / ensemble | 0,0045 / 0,0135 ms | 0,0046 / 0,0135 ms |

- **Yaklaşık 3 kat,** beklendiği gibi: bir yerine üç ileri geçiş.
- **3'ün biraz altında,** çünkü çalıştırma başına sabit bazı işler (döngü, son argmax) üç kez değil bir kez yapılır.
- **A ve B'nin maliyeti aynıdır,** çünkü mimarileri aynıdır.

### D3. Maliyet-fayda hesabı

- **Giderilen hata payı:**
  - A1 görüntülerin 100 − 91,97 = %8,03'ünde yanlış ve Ensemble A bu puanların 1,13'ünü gideriyor: 1,13 / 8,03 = **%14,1**, yaklaşık 7'de 1.
  - B için: 0,59 / 8,48 = **%7,0**.
- **Görüntü başına ek süre:** 0,0135 − 0,0045 ≈ **0,009 ms**, yani tüm test seti için yaklaşık 89 ms.
- **Karar:**
  - Doğruluk önemliyse ve biraz ek gecikme sorun değilse A buna değer.
  - B değmez: aynı maliyet, yarı kazanç ve en iyi tek seed modelinden yalnızca 0,14 puan fazla.
  - Hızın önemli olduğu yerde tek model daha iyi seçimdir.
- **Mutlak ve göreli maliyet:** 3 kat, *göreli* bedeldir. Bu küçük CNN için mutlak olarak çok küçüktür, ama büyük modellerde ya da yüksek istek hacimlerinde önemli olur.

### D4. Rapor yapısı

| Bölüm | İçerik | Sayıların kaynağı |
|---|---|---|
| 1 Introduction | Motivasyon, üç araştırma sorusu | — |
| 2 Dataset and Method | Veri, CNN, eğitim ayarları, çeşitlilik stratejileri, ortalama | `config.py`, `training_history.json` |
| 3 Results RQ1 | Tablo 1 | `results/rq1_rq2_metrics.json` |
| 4 Results RQ2 | Tablo 2, grafikler, sınıf bazında | `results/rq1_rq2_metrics.json`, `results/rq2_*.png` |
| 5 Results RQ3 | Tablo 3–4, karar | `results/latency_trained_cuda_bs256.json` |
| 6 Discussion | Çeşitliliğin neden yardım ettiği ve nerede etmediği | Bölüm 3–5 |
| 7 Conclusion | Her araştırma sorusuna bir cevap | Bölüm 3–5 |

---

## Bölüm E: Sunum planı

Ders, her biri farklı bir üye tarafından sunulan üç bölüm (Introduction, Methodology, Results) istiyor ve sunum **10 dakikaya** sığmalı (süre notun %20'si). Slayt numaraları sunumla (`slides/ensemble-diversity.html`) aynıdır. Konuşma metninin tamamı `docs/presenter_notes_tr.md` dosyasında.

| Slaytlar | Bölüm | İçerik | Sunan | Süre |
|---|---|---|---|---|
| 1–6 | 01 Introduction | Başlık, soru, veri, model ve kütüphaneler, kim ne yaptı | **Kerem Can Baş** | yaklaşık 2,5 dk |
| 7–10 | 02 Methodology | İş akışı şeması, iki çeşitlilik stratejisi ve eğitim ayarları, ortalama | **Abdulvahap Akdağ** | yaklaşık 3 dk |
| 11–17 | 03 Results | Metrikler, doğruluk grafiği, çeşitlilik tablosu, düzeltilen/bozulan, maliyet tablosu, sonuç | **Akif Şenyiğit** | yaklaşık 4 dk |
| 18 | Sorular | Herkes kendi kısmıyla ilgili soruları cevaplar; olası sorular Bölüm A6'da | **Herkes** | sunumdan sonra |

**Geçişler:**
- Kerem 6. slaytı "Şimdi yöntemimizi Abdulvahap anlatacak." diyerek kapatır.
- Abdulvahap 10. slaytı "Şimdi sonuçları Akif gösterecek." diyerek kapatır.

**Birlikte süre tutarak prova yapın** ve 10 dakikada ya da biraz altında kalın. Sunumu tarayıcıda açıp tam ekran için F11'e basın; slaytlar arasında ok tuşları ya da boşluk tuşuyla geçin.

**Kod**, her adımı açıklamalarla anlatan ve tüm sonuçları gösteren `ensemble_diversity.ipynb` notebook'unda; ders, kodun notebook biçiminde olmasını istiyor.
