# Sunucu Notları

> 10 dakikalık sunum (`slides/ensemble-diversity.html`) için slayt slayt notlar.
> Ders, her biri farklı bir üye tarafından sunulan üç bölüm istiyor: **Introduction (Giriş)**, **Methodology (Yöntem)**, **Results (Sonuçlar)**.
> Her slayt için:
> - **Ekranda:** izleyicinin gördüğü;
> - **Söylenecek:** sade, konuşma dilinde önerilen metin. Kelimesi kelimesine okumayın; ana noktaları bilin.
> - **Gösterilecek:** dikkatin çekileceği tek şey;
> - **Sorulursa:** olası sorulara kısa cevaplar.
>
> Bu, `presenter_notes.md` dosyasının Türkçe sürümüdür. Sunum İngilizce yapılacaksa İngilizce konuşma metni o dosyadadır.
> Her kavramın arka planı `docs/project_guide_tr.md` dosyasında.

| Bölüm | Slaytlar | Sunan | Süre |
|---|---|---|---|
| 01 Introduction | 1–6 | **Kerem Can Baş** | yaklaşık 2,5 dk |
| 02 Methodology | 7–10 | **Abdulvahap Akdağ** | yaklaşık 3 dk |
| 03 Results | 11–17 | **Akif Şenyiğit** | yaklaşık 4 dk |
| Sorular | 18 | Herkes | 10 dakikadan sonra |

**Süre sınırı notun bir parçası (%20).** Süre tutarak prova yapın ve 10 dakikada ya da biraz altında kalın.

**Sunumu çalıştırmak:**
- Dosyayı tarayıcıda açın ve tam ekran için **F11**'e basın.
- **→ / Boşluk:** sonraki slayt. **←:** önceki slayt.
- **Sunum sırasında `E`'ye basmayın:** metin düzenleme modunu açar.

---

## 01 Introduction: Kerem Can Baş (slayt 1–6, yaklaşık 2,5 dk)

### Slayt 1: Başlık
- **Söylenecek:** "Merhaba, biz Abdulvahap, Akif ve Kerem. Projemiz, farklı hatalar yapan birkaç sinir ağını birleştirmenin daha iyi bir sınıflandırıcı verip vermediğini ve ek maliyete değip değmediğini soruyor."

### Slayt 2: Bölüm 01, Introduction
- **Söylenecek:** "Veriyi, modeli, kütüphaneleri ve kimin ne yaptığını anlatacağım." (Hızlıca geçin.)

### Slayt 3: Soru
- **Ekranda:** "Can three models that make different mistakes beat each one?" ve üç soru: Accuracy, Diversity, Cost.
- **Söylenecek:** "Üç model farklı hatalar yaparsa, bir görüntüde yanlış olan tek model, doğru olan iki model tarafından geçilebilir. Üç soru soruyoruz. Her ensemble üyelerinin her birini geçiyor mu? Modeller gerçekten farklı hatalar yapıyor mu ve kazancı bu mu açıklıyor? Ve üç model üç kat uzun sürdüğüne göre, kazanç buna değer mi?"

### Slayt 4: Veri
- **Ekranda:** 70.000 görüntü, 28×28, 10 sınıf, 60k/10k ayrımı; sınıf isimleri, dördü kırmızı.
- **Söylenecek:** "Fashion-MNIST'i kullandık: 10 sınıfta 70.000 küçük gri tonlamalı giysi görüntüsü; resmi ayrımla 60.000 eğitim, 10.000 test. Kırmızı dört sınıf bu boyutta birbirine benziyor ve hataların çoğu burada oluyor."
- **Gösterilecek:** kırmızı sınıflar.

### Slayt 5: Model ve kütüphaneler
- **Ekranda:** bloklar halinde CNN (421.642 parametre); beş kütüphane kutusu.
- **Söylenecek:** "Altı modelin hepsi aynı küçük CNN: ReLU ve max-pooling içeren iki evrişim bloğu, 128 birimlik bir dense katman ve 10 sınıf üzerinde softmax. Modeli PyTorch'la kurduk, veriyi torchvision'la yükledik, ensemble ve metrikleri NumPy'la, grafikleri Matplotlib'le yaptık ve Google Colab'ın T4 GPU'sunda bir Jupyter notebook'ta eğittik."
- **Sorulursa:**
  - *Neden bu kadar küçük?* Altı modelin hızlıca eğitilmesi gerekiyordu ve küçük bir model karşılaştırmayı basit tutuyor.

### Slayt 6: Kim ne yaptı
- **Ekranda:** her üye için bir kart.
- **Söylenecek:** "Abdulvahap veri hattını ve modeli kurdu ve altı modelin hepsini eğitti. Akif doğruluk ve çeşitlilik analizini yaptı. Ben projeyi planladım, çıkarım süresini ölçtüm, raporu ve sunumu hazırladım. Şimdi yöntemimizi Abdulvahap anlatacak."
- **Geçiş:** Abdulvahap'a.

---

## 02 Methodology: Abdulvahap Akdağ (slayt 7–10, yaklaşık 3 dk)

### Slayt 7: Bölüm 02, Methodology
- **Söylenecek:** "Yöntemimizi adım adım anlatacağım."

### Slayt 8: İş akışı (akış şeması)
- **Ekranda:** oklarla bağlı, iki satırda sekiz adım.
- **Söylenecek:** "Bütün süreç burada.
  - Önce Fashion-MNIST'i yükleyip normalize ediyoruz.
  - İkinci olarak iki şekilde çeşitlilik yaratıyoruz; bunu birazdan anlatacağım.
  - Üçüncü olarak bir Colab T4 GPU'sunda altı CNN eğitiyoruz.
  - Dördüncü olarak her modelin ağırlıklarını ve 10.000 test görüntüsünün hepsi için tahmin ettiği olasılıkları kaydediyoruz.
  - Sonraki her şey yalnızca bu kayıtlı dosyalardan çalışıyor: her ensemble için olasılıkların ortalamasını alıyoruz, doğruluğu ölçüyoruz, çeşitliliği ölçüyoruz ve son olarak sabit bir GPU'da tek modelin süresini ensemble'la karşılaştırıyoruz."
- **Gösterilecek:** okları 1. adımdan 8. adıma kadar takip edin.

### Slayt 9: Modelleri farklılaştırmanın iki yolu
- **Ekranda:** siyah panel "Different seeds" (A); kırmızı panel "Different data" (B); altta eğitim ayarları.
- **Söylenecek:** "Ensemble A: üç model de tam olarak aynı 60.000 görüntüyü görüyor, ama her biri farklı bir rastgele seed'le başlıyor; seed başlangıç ağırlıklarını ve karıştırma sırasını belirliyor. Ensemble B: seed'i sabitleyip veriyi değiştiriyoruz. Her model bir bootstrap örnekleminde eğitiliyor: yerine koyarak çekilmiş 60.000 görüntü, yani yalnızca yaklaşık %63'ü benzersiz. Her model aynı ayarları kullanıyor: çapraz entropi kaybı, öğrenme oranı 0,001 olan Adam, 128'lik batch'ler, 10 epoch ve hiçbir ayar yapılmadan."
- **Sorulursa:**
  - *Neden %63?* n öğeden yerine koyarak n kez çekilince yaklaşık 1 − 1/e ≈ %63,2'si benzersiz kalır.

### Slayt 10: Ortalama alarak birleştirme
- **Ekranda:** Shirt ve T-shirt için üç modelin olasılıkları ve ortalamaları.
- **Söylenecek:** "Her model her sınıf için bir olasılık üretiyor ve ensemble bunların ortalamasını alıyor. Burada gerçek sınıf T-shirt. Model 1 yanlışlıkla gömlek diyor, ama ortalamadan sonra T-shirt 0,50'ye 0,43 ile kazanıyor. Şimdi sonuçları Akif gösterecek."
- **Gösterilecek:** "Says: Shirt ✗", sonra ortalama sütunu.
- **Geçiş:** Akif'e.

---

## 03 Results: Akif Şenyiğit (slayt 11–17, yaklaşık 4 dk)

### Slayt 11: Bölüm 03, Results
- **Söylenecek:** "Sonuçlarımız burada: metrikler, tablolar ve grafikler."

### Slayt 12: Kullandığımız metrikler
- **Ekranda:** dört metrik tanımı.
- **Söylenecek:** "Dört metrik kullandık. Doğruluk ve ensemble'ın en iyi üyesine göre kazancı. İkili uyuşmazlık: iki üyenin ne sıklıkla farklı sınıf tahmin ettiği. Düzeltilen ve bozulan: ensemble'ın düzelttiği görüntüler ve bir üye doğru olduğu halde yanlış bildiği görüntüler. Ve gecikme çarpanı: ensemble'ın tek modelden ne kadar yavaş olduğu."

### Slayt 13: İki ensemble da her üyeyi geçiyor
- **Ekranda:** altı modelin ve iki ensemble'ın çubuk grafiği; +1,13 ve +0,59.
- **Söylenecek:** "İki ensemble da üyelerinin her birini geçiyor. Seed ensemble'ı %93,10'a ulaşıyor, en iyi üyesinden 1,13 puan yukarıda. Bootstrap ensemble'ı %92,11'e ulaşıyor, en iyi üyesinden 0,59 puan yukarıda."
- **Gösterilecek:** iki koyu ensemble çubuğu.
- **Not:** eksen farkları görünür kılmak için %89'dan başlıyor.

### Slayt 14: B daha çok anlaşamıyor, ama daha az kazanıyor
- **Ekranda:** çeşitlilik tablosu; kırmızı kutu "Why? Weaker members."
- **Söylenecek:** "Bootstrap modelleri daha çok anlaşamıyor, %6,94'e karşı %7,36, ve iki ensemble da görüntülerin yaklaşık aynı payını düzeltiyor. Ama B daha çok bozuyor: %2,85'e karşı %3,37. Nedeni sağda: bootstrap modelleri tekrarlanan görüntüleri ezberliyor, bu yüzden test setinde daha zayıflar ve zayıf bir çoğunluk doğru üyeyi daha sık geçiyor."

### Slayt 15: Ortalama, bozduğundan çok daha fazlasını düzeltiyor
- **Ekranda:** A ve B için düzeltilen, bozulan ve net çubukları.
- **Söylenecek:** "Görüntü sayısı olarak: A 640 görüntüyü düzeltip 285'ini bozuyor, net kazanç 355. B 646'sını düzeltiyor ama 337'sini bozuyor, bu yüzden net kazancı yalnızca 309."

### Slayt 16: Üç model, üç kat süre
- **Ekranda:** maliyet tablosu; "Worth it for A, not B" kutusu.
- **Söylenecek:** "Sabit bir RTX 4060'ta tek model tüm test seti için yaklaşık 45 milisaniye, ensemble yaklaşık 135 milisaniye harcıyor: neredeyse tam üç kat. A için bu, 1,13 puan kazandırıyor ve en iyi modelin hatalarının yedide birini gideriyor; görüntü başına yalnızca 0,009 milisaniye ek süreyle. B aynı maliyeti yarı kazanç için ödüyor."
- **Sorulursa:**
  - *Neden 3'ün biraz altında?* Bazı sabit işler üç kez değil bir kez yapılıyor.

### Slayt 17: Sonuç
- **Söylenecek:** "Özetlersek: iki ensemble da her üyesini geçiyor. Ortalama, bozduğundan çok daha fazlasını düzeltiyor, ama daha çok anlaşmazlık daha çok kazanç demek olmadı, çünkü bootstrap üyeleri daha zayıftı. Ensemble yaklaşık üç kat çıkarım süresine mal oluyor: doğruluk önemliyse seed ensemble'ı için buna değer, bootstrap için değmez. Çeşitlilik yardım eder, yeter ki üyeler güçlü kalsın. Teşekkürler."

---

## Herkes: sorular (slayt 18)

| Sorunun konusu | Cevaplayan |
|---|---|
| Veri, CNN, eğitim, seed'ler, bootstrap, Colab | Abdulvahap |
| Doğruluk, anlaşmazlık, düzeltilen/bozulan, sınıflar, grafikler | Akif |
| Süre ölçümü, maliyet, karar, rapor, proje planı | Kerem |

- En olası sorular ve kısa cevapları `docs/project_guide_tr.md` Bölüm A6'da.
- **Bir cevabı bilmiyorsanız** bunu söyleyin ve soruyu o kısmı yapan üyeye devredin.

---

## Sunumdan önce: kontrol listesi

- ☐ Birlikte, **süre tutarak** bir tam prova: en fazla 10 dakika.
- ☐ Sunum, sunum bilgisayarında açılıyor. İnternetsiz çalışır: fontlar dosyanın içinde.
- ☐ Her sunan kişi ilk cümlesini ve geçiş cümlesini biliyor.
- ☐ Her sunan kişi notsuz açıklayabiliyor:
  - Kerem: projenin ne sorduğunu ve kimin ne yaptığını;
  - Abdulvahap: iş akışını ve bootstrap örnekleminin ne olduğunu;
  - Akif: B'nin neden daha çok anlaşamayıp daha az kazandığını.
