# Sunucu Notları

> Sunum (`slides/ensemble-diversity.html`) için slayt slayt notlar.
> Her slayt için:
> - **Sunan** kişi ve yaklaşık süre;
> - **Ekranda:** izleyicinin gördüğü;
> - **Söylenecek:** sade, konuşma dilinde önerilen metin. Kelimesi kelimesine okumayın; ana noktaları bilin.
> - **Gösterilecek:** dikkatin çekileceği tek şey;
> - **Sorulursa:** olası sorulara kısa cevaplar.
>
> Bu, `presenter_notes.md` dosyasının Türkçe sürümüdür. Sunum İngilizce yapılacaksa İngilizce konuşma metni o dosyadadır.
> Her kavramın arka planı `docs/project_guide_tr.md` dosyasında.

**Toplam:** 20 slayt, yaklaşık 15 dakika, artı sorular.

**Sunumu çalıştırmak:**
- Dosyayı tarayıcıda açın ve tam ekran için **F11**'e basın.
- **→ / Boşluk:** sonraki slayt. **←:** önceki slayt.
- **Sunum sırasında `E`'ye basmayın:** metin düzenleme modunu açar.

---

## Kerem Can Baş: açılış (slayt 1–2, yaklaşık 1,5 dk)

### Slayt 1: Başlık
- **Ekranda:** "Does model diversity make ensembles better?", ekip isimleri, %93,10 yazan kırmızı panel.
- **Söylenecek:** "Merhaba, biz Abdulvahap, Akif ve Kerem. Projemiz basit bir soru soruyor: farklı hatalar yapan birkaç sinir ağını birleştirirsek daha iyi bir sınıflandırıcı elde eder miyiz, ve bu ek maliyete değer mi? Sağdaki sayı, %93,10, en iyi ensemble'ımızın doğruluğu. Sunumun sonunda bu sayının nereden geldiğini ve maliyetini göreceksiniz."
- **Gösterilecek:** %93,10.

### Slayt 2: Fikir
- **Ekranda:** "Three models that make different mistakes can outvote each other's errors."
- **Söylenecek:** "Sezgi şu: üç model *farklı* hatalar yaparsa, herhangi bir görüntüde yanlış olan tek model, doğru olan iki model tarafından geçilebilir. Ama bir sorun var: üç modeli çalıştırmak üç kat uzun sürer. Bu yüzden iki tarafa da bakıyoruz: ne kadar doğruluk kazanıyoruz ve bunun maliyeti ne? Deneyi nasıl kurduğumuzu Abdulvahap anlatacak."
- **Geçiş:** Abdulvahap'a.

---

## Abdulvahap Akdağ: kurulum (slayt 3–7, yaklaşık 4 dk)

### Slayt 3: Fashion-MNIST
- **Ekranda:** 70.000 görüntü; 28×28; 10 sınıf; 60k/10k ayrımı; sınıf isimleri, dördü kırmızı.
- **Söylenecek:** "Fashion-MNIST'i kullandık: 28'e 28 piksel, 10 sınıfta 70.000 küçük gri tonlamalı giysi görüntüsü. Resmi ayrımı koruduk: eğitim için 60.000, test için 10.000 görüntü. Test görüntüleri eğitim sırasında hiç görülmüyor. Kırmızı olan dört sınıf, yani T-shirt, kazak, mont ve gömlek, bu çözünürlükte birbirine çok benziyor ve hataların çoğu burada oluyor."
- **Gösterilecek:** kırmızı sınıflar.
- **Sorulursa:**
  - *Neden bu veri seti?* Birçok modeli hızlıca eğitecek kadar küçük ve benzer sınıfları modellere anlaşmazlık için alan bırakıyor.

### Slayt 4: Model
- **Ekranda:** bloklar halinde CNN; 421.642 parametre; Adam, öğrenme oranı 0,001, batch 128, 10 epoch, T4 GPU.
- **Söylenecek:** "Altı modelin hepsi aynı küçük CNN'i kullanıyor. Görüntü, her birinde ReLU ve max-pooling olan iki evrişim bloğundan geçiyor; bunlar görüntüyü 28'den 14'e, sonra 7 piksele küçültüyor. Ardından 128 birimlik bir dense katman ve son katman her sınıf için bir olasılık veriyor. Toplam yaklaşık 420 bin parametre. Her model aynı şekilde eğitildi: Adam optimizer, öğrenme oranı 0,001, 128'lik batch'ler, 10 epoch, Google Colab'da T4 GPU'da. Hiçbir ayar yapmadık; yalnızca rastgeleliğin kaynağı değişiyor."
- **Gösterilecek:** blok diyagramı, soldan sağa.
- **Sorulursa:**
  - *Neden bu kadar küçük?* Altı modelin hızlıca eğitilmesi gerekiyordu ve küçük bir model karşılaştırmayı basit tutuyor.
  - *Parametrelerin çoğu nerede?* İlk dense katmanda: 3.136 × 128.

### Slayt 5: Modelleri farklılaştırmanın iki yolu
- **Ekranda:** siyah panel "Different seeds" (Ensemble A); kırmızı panel "Different data" (Ensemble B).
- **Söylenecek:** "Her biri üç modelden oluşan iki ensemble kurduk.
  - Ensemble A'da üç model de tam olarak aynı 60.000 görüntüyü görüyor, ama her biri farklı bir rastgele seed'le başlıyor. Seed, başlangıç ağırlıklarını ve görüntülerin karıştırılma sırasını belirliyor.
  - Ensemble B'de ise seed'i sabitleyip veriyi değiştiriyoruz. Her model bir bootstrap örneklemi alıyor: *yerine koyarak* çekilmiş 60.000 görüntü. Bu, görüntülerin yalnızca yaklaşık %63'ünün benzersiz olduğu, geri kalanının tekrar olduğu anlamına geliyor.

  Yani A rastgeleliği, B veriyi değiştiriyor."
- **Gösterilecek:** iki panelin başlıkları.
- **Sorulursa:**
  - *Neden %63?* n öğeden yerine koyarak n kez çekildiğinde beklenen benzersiz oran 1 − 1/e ≈ %63,2'dir.

### Slayt 6: Olasılıkların ortalaması
- **Ekranda:** Shirt ve T-shirt için üç küçük çubuk grafik (Model 1, 2, 3) ve bunların ortalaması.
- **Söylenecek:** "Üç model nasıl tek bir karar veriyor? Her model her sınıf için bir olasılık üretiyor ve biz bunların ortalamasını alıyoruz. Bu örnekte gerçek sınıf T-shirt. Model 1 yanılıyor: 0,55'le gömlek diyor. Model 2 ve 3 doğru. Ortalamadan sonra T-shirt 0,50, gömlek 0,43 oluyor, yani ensemble doğru biliyor. Model 1'in hatası çoğunlukla geçiliyor."
- **Gösterilecek:** Model 1'in altındaki "Says: Shirt ✗", sonra ortalama sütunu.
- **Sorulursa:**
  - *Neden çoğunluk oylaması değil?* Ortalama, her modelin ne kadar emin olduğunu da kullanıyor ve üçünün de farklı düşündüğü durumları çözüyor.

### Slayt 7: Üç soru
- **Ekranda:** 01 Accuracy, 02 Diversity, 03 Cost.
- **Söylenecek:** "Bu yüzden üç soru soruyoruz. Birincisi, doğruluk: her ensemble üyelerinin her birini geçiyor mu? İkincisi, çeşitlilik: modeller gerçekten farklı hatalar yapıyor mu ve kazancı bu mu açıklıyor? Üçüncüsü, maliyet: kazanç ek süreye değer mi? İlk ikisini Akif anlatacak."
- **Geçiş:** Akif'e.

---

## Akif Şenyiğit: doğruluk ve çeşitlilik (slayt 8–14, yaklaşık 5 dk)

### Slayt 8: Bölüm "01 Accuracy"
- **Söylenecek:** "Doğrulukla başlayalım." (Hızlıca geçin.)

### Slayt 9: İki ensemble de her üyeyi geçiyor
- **Ekranda:** altı modelin ve iki ensemble'ın çubuk grafiği; sağda +1,13 ve +0,59.
- **Söylenecek:** "10.000 test görüntüsü üzerinde altı model ve iki ensemble burada. Açık renkli çubuklar tek modeller, koyu çubuklar ensemble'lar. İki ensemble da üyelerinin her birini geçiyor. Seed ensemble'ı %93,10'a ulaşıyor, en iyi üyesinden 1,13 puan yukarıda. Bootstrap ensemble'ı %92,11'e ulaşıyor, en iyi üyesinden 0,59 puan yukarıda. Ayrıca bootstrap modellerinin, yani kırmızı olanların, tek tek seed modellerinden daha zayıf olduğuna dikkat edin."
- **Gösterilecek:** iki koyu ensemble çubuğu, sonra +1,13 / +0,59.
- **Not:** eksen farkları görünür kılmak için %89'dan başlıyor. Ölçek sorulursa bunu söyleyin.
- **Sorulursa:**
  - *1,13 puan çok mu?* 10.000 görüntüde 113 doğru tahmin daha demek, en iyi modelin hatalarının yaklaşık yedide biri. Her model bir kez eğitildi, bu yüzden anlamlılık testi yapmadık.

### Slayt 10: Bölüm "02 Diversity"
- **Söylenecek:** "Yani ensemble'lar yardım ediyor. Ama neden, ve neden A, B'den daha çok yardım ediyor?"

### Slayt 11: Görüntülerin ~%7'sinde anlaşamıyorlar
- **Ekranda:** %6,94 (A) ve %7,36 (B), uzlaşma tablolarıyla.
- **Söylenecek:** "Önce iki modelin ne sıklıkla anlaşamadığını ölçtük. Ortalamada iki seed modeli test görüntülerinin %6,94'ünde farklı sınıf tahmin ediyor; iki bootstrap modeli %7,36'sında. Yani bootstrap modelleri *daha çok* anlaşamıyor. İki durumda da üçü görüntülerin yaklaşık %90'ında aynı fikirde: bunlar kolay görüntüler ve ortalama burada hiçbir şeyi değiştiremez. Ensemble yalnızca kalan %10'da fark yaratıyor."
- **Gösterilecek:** iki büyük yüzde.

### Slayt 12: Daha çok anlaşmazlık, ama daha az kazanç
- **Ekranda:** A ve B için düzeltilen, bozulan ve net çubukları.
- **Söylenecek:** "B daha çok anlaşamıyorsa neden daha az kazanıyor? Görüntüleri iki türe ayırdık:
  - *Düzeltilen:* en az bir üye yanlış olduğu halde ensemble doğru.
  - *Bozulan:* en az bir üye doğru olduğu halde ensemble yanlış.

  İki ensemble da neredeyse aynı sayıda görüntüyü düzeltiyor: 640 ve 646. Ama B, A'nın 285'ine karşı 337 görüntüyü bozuyor. Bu yüzden B'nin net kazancı daha küçük: 355'e karşı 309."
- **Gösterilecek:** iki "Broken" çubuğu.

### Slayt 13: Neden? Bootstrap modelleri daha zayıf
- **Ekranda:** seed modelleri %96,3 eğitim / %91,76 test; bootstrap modelleri %98,1 / %90,96.
- **Söylenecek:** "Nedeni üyelerin kendi kalitesi. Bootstrap modelleri tekrarlanan görüntüler gördüğü için daha çok ezberliyor: eğitim doğruluğu daha yüksek, ama test doğruluğu daha düşük. Bu aşırı öğrenme (overfitting). Üyeler zayıf olduğunda, iki yanlış modelin tek doğru modeli geçmesi daha sık oluyor. Yani ders şu: çeşitlilik yalnızca her üye doğru kalmaya devam ederse işe yarar."
- **Gösterilecek:** kırmızı paneldeki %98,1 ve %90,96.

### Slayt 14: Hiçbir ortalamanın düzeltemeyeceği %4
- **Ekranda:** üç üyenin de yanlış bildiği 405 görüntü (A), sınıf dağılımı çubuğuyla; sağda sınıf bazında kazançlar.
- **Söylenecek:** "Bir de sınır var. 405 test görüntüsü, yani yaklaşık %4'ü, üç seed modeli için de yanlış ve ortalama bunları düzeltemiyor. Çoğu gömlek, T-shirt, kazak ve mont; yalnızca gömlekler bunların 153'ü. Sağda ensemble'ın nerede yardım ettiğini görüyorsunuz: kazak, elbise ve T-shirt 3 ile 4,3 puan arasında kazandı, ama gömlek en zor sınıf olarak kaldı. Yani ortalama yardım ediyor, ama maliyeti ne? Bunu Kerem cevaplayacak."
- **Gösterilecek:** kırmızı Shirt parçası, sonra Shirt satırı (−0,6).
- **Geçiş:** Kerem'e.

---

## Kerem Can Baş: maliyet ve sonuç (slayt 15–19, yaklaşık 4 dk)

### Slayt 15: Bölüm "03 Cost"
- **Söylenecek:** "Şimdi bu kazançların bedeli."

### Slayt 16: Üç model, üç kat süre
- **Ekranda:** süre çubukları: tek model 45,3 / 45,5 ms, ensemble 134,7 / 134,9 ms; ×2,98 / ×2,96; görüntü başına +0,009 ms.
- **Söylenecek:** "10.000 test görüntüsünün hepsini sınıflandırmanın sabit bir GPU'da, bir RTX 4060'ta, ne kadar sürdüğünü ölçtük. Önce 5 ısınma çalıştırması yaptık, sonra 20 ölçülen çalıştırmanın ortalamasını aldık. Tek model yaklaşık 45 milisaniye sürüyor; modelleri art arda çalıştıran üç modelli ensemble yaklaşık 135. Bu neredeyse tam olarak üç kat. Ortalama alma adımının kendisi pratikte hiçbir maliyet getirmiyor. Görüntü başına bu yalnızca 0,009 milisaniye ek süre demek."
- **Gösterilecek:** ×2,98 / ×2,96.
- **Sorulursa:**
  - *Neden 3'ün biraz altında?* Döngü ve son karar gibi bazı sabit işler üç kez değil bir kez yapılıyor.
  - *Neden Colab'da değil?* Colab GPU'ları oturumdan oturuma değişiyor; sabit bir yerel GPU kararlı sayılar veriyor. Süre eğitilmiş ağırlıklara değil, yalnızca mimariye bağlı.

### Slayt 17: Ek maliyete değer mi?
- **Ekranda:** siyah panel "Yes, when accuracy matters" (A); kırmızı panel "Hard to justify" (B).
- **Söylenecek:** "Peki buna değer mi?
  - Seed ensemble'ı için, doğruluk önemliyse evet: 3 kat süre karşılığında en iyi modelin hatalarının yaklaşık yedide birini gideriyor ve ek süre mutlak olarak çok küçük.
  - Bootstrap ensemble'ının gerekçelendirmesi zor. Aynı 3 kat maliyeti yarı kazanç için ödüyor ve en iyi tek seed modelimizden yalnızca 0,14 puan daha iyi.
  - Ve her milisaniye önemliyse, örneğin çok sayıda isteğe hizmet verirken ya da küçük bir cihazda, iyi eğitilmiş tek bir model daha iyi seçim."
- **Gösterilecek:** iki panelin başlıkları.

### Slayt 18: Sınırlamalar
- **Ekranda:** altı kutu: tek mimari, tek veri seti, üç model, her biri bir çalıştırma, yalnızca sıralı, tek makine.
- **Söylenecek:** "Bazı sınırlar var. Tek bir veri setinde tek bir mimariyi, tam üç modelle test ettik; her model bir kez eğitildi, bu yüzden istatistiksel anlamlılığı test etmedik. Modelleri art arda çalıştırdık ve süreyi tek bir makinede ölçtük. Farklı seçimler hem kazançları hem maliyetleri değiştirebilir."

### Slayt 19: Sonuç
- **Ekranda:** 01 Accuracy, 02 Diversity, 03 Cost, her biri cevabıyla.
- **Söylenecek:** "Özetlersek:
  - İki ensemble da her üyesini geçiyor: %93,10 ve %92,11.
  - Ortalama, bozduğundan çok daha fazlasını düzeltiyor, ama daha çok anlaşmazlık daha çok kazanç anlamına gelmedi, çünkü bootstrap modelleri daha zayıftı.
  - Ve ensemble yaklaşık üç kat çıkarım süresine mal oluyor: doğruluk önemliyse seed ensemble'ı için buna değer, bootstrap için değmez.

  Tek cümleyle: çeşitlilik yardım eder, yeter ki üyeler güçlü kalsın."
- **Gösterilecek:** slayt başlığı.

---

## Herkes: sorular (slayt 20)

- **Ekranda:** "Thank you. Questions?"
- **Kerem söyler:** "Dinlediğiniz için teşekkürler. Sorularınızı memnuniyetle cevaplarız."
- **Kim neyi cevaplar:**

| Sorunun konusu | Cevaplayan |
|---|---|
| Veri, CNN, eğitim, seed'ler, bootstrap, Colab | Abdulvahap |
| Doğruluk, anlaşmazlık, düzeltilen/bozulan, sınıflar, grafikler | Akif |
| Süre ölçümü, maliyet, karar, rapor | Kerem |

- En olası sorular ve kısa cevapları `docs/project_guide_tr.md` Bölüm A6'da. Herkes sunumdan önce o bölümü okumalı.
- **Bir cevabı bilmiyorsanız** bunu söyleyin ve soruyu devredin: "Modelleri Abdulvahap eğitti, bunu en iyi o cevaplar." Tahmin etmekten iyidir.

---

## Sunumdan önce: kontrol listesi

- [ ] Herkes proje rehberinin A bölümünü ve kendi B, C ya da D bölümünü okudu.
- [ ] Birlikte, süre tutarak bir tam prova yapıldı. Hedef: yaklaşık 15 dakika.
- [ ] Sunum, sunum bilgisayarında açılıyor. İnternetsiz çalışır: fontlar dosyanın içinde.
- [ ] Her sunan kişi, ilk slaytının ilk cümlesini ve geçiş cümlesini biliyor.
- [ ] Her sunan kişi notsuz açıklayabiliyor:
  - B'nin neden daha çok anlaşamayıp daha az kazandığını (Akif);
  - bootstrap örnekleminin ne olduğunu (Abdulvahap);
  - maliyetin neden yaklaşık 3 kat olduğunu (Kerem).
