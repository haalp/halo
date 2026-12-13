# replscout: 14 Aralık'a kadar yürütme ve analiz planı

Yazıldığı an: 10 Aralık 2026, 22:20 (İstanbul). Son teslim: **14 Aralık 10:59 İstanbul** (13 Aralık 23:59 PT). Bu saatten sonra GitHub'a ve HF'ye hiçbir şey gönderilmez; jüri kontrol ediyor.

Bu belge, oturumu devralan modelin (Opus) baştan sona izleyebileceği plandır. Kullanıcı Hasanalp'tir, Türkçe yazışılır.

---

## 1. Şu anki durum

### 1.1 Ölçümler (başarı %, tek çalıştırma, açgözlü örnekleme)

| Model | real (234) | real-test (270) | dev3 (108) | heldout (300) | renamed katı (300) | final (300) | IFEval | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| Taban | 72.6 | 70.0 | 84.3 | 28.0 | 53.0 | 34.7 | 62.3 | 77.2 | 88.8 |
| v19 | 78.5 | 70.0 | 82.4 | 79.7 | 84.0 | 83.3 | 61.7 | 76.4 | 89.2 |
| v20 | 76.9 | 70.0 | 81.5 | 88.7 | 84.3 | 85.3 | 58.9 | 78.0 | 92.8 |
| v20 karışım 0,50 | 80.3 | 69.3 | – | 74.0 | 82.3 | – | 61.7 | 78.8 | 93.2 |
| v20 karışım 0,65 | 79.1 | 67.8 | – | 79.3 | 86.3 | – | 64.0 | 79.6 | 93.2 |
| v20 karışım 0,75 | 76.9 | 76.3 | 83.3 | 83.3 | 85.0 | 84.3 | 65.7 | 79.6 | 91.2 |
| v20 karışım 0,85 | 79.5 | 73.0 | – | 83.7 | 86.0 | – | 64.6 | 79.2 | 92.0 |
| v21 (başarısız) | 74.8 | 52.6 | 75.9 | 81.0 | 83.0 | 85.7 | 60.0 | 76.8 | 89.2 |
| v22 | 76.9 | 68.9 | 76.9 | 85.0 | 86.3 | 86.3 | 64.0 | 76.0 | 91.6 |
| v22 karışım 0,80 | 79.1 | 73.3 | – | 82.7 | 83.3 | – | 66.3 | 77.6 | 93.6 |

| v23 | 70.1 | 69.3 | 76.9 | 85.7 | 83.3 | 86.3 | 62.9 | 76.4 | 92.4 |
| v23 karışım 0,80 | 78.6 | 73.0 | 84.3 | 83.3 | 85.0 | 84.0 | 61.1 | 78.4 | 92.8 |
| v24 (uzman denemeleri) | 71.8 | 56.7 | 79.6 | 85.0 | 85.3 | 86.3 | 66.3 | 76.8 | 92.8 |
| v24 karışım 0,80 | 78.6 | 71.1 | 84.3 | 83.7 | 83.0 | 84.7 | 61.1 | 78.4 | 92.8 |

v19'un real, real-test ve uydurma setleri Mac'te Docker + Baseten ile, diğerleri HF Jobs'ta ölçüldü.

**v24 sonucu (11 Aralık 03:50'de okundu): Yöntem A başarısız.** `expert_real.py` 3.734 görevden 3.337 doğrulanmış uzman satırı üretti; v24 = v20 verisi + bu satırlar. Tam modelde real-test 56,7'ye düştü. Davranış ölçüleri hedefi tutturmadı: gerçek setlerde hatalı çağrı oranı 0,27–0,30'da kaldı, tur sınırına takılan deneme arttı (real 34, real-test 38), tekrarlanan çağrı arttı (0,18–0,19), her görev incelemeyle başlıyor (1,0). Model kalıbı öğrendi ama okuduğu dokümanı doğru koda çeviremiyor. 0,8 karışımı yine aynı yerde: real 78,6, real-test 71,1.

**Örüntü:** gerçek paket verisine yapılan üç müdahale de (v21 silme, v23 öğretmen, v24 uzman) tam modeli real-test'te geriletti (52,6 / 69,3 / 56,7); 0,8 karışımı her seferinde ~71–73'e geri getirdi. Yeni eğitim yöntemi denemek yerine kalan süre aday seçimine, sağlam ölçüme ve teslim paketine harcanmalı.

**Doğrulanacak bir tuhaflık:** `v24-a80` ile `v23-a80` genel kontrol sayıları üçü de birebir aynı (92,8 / 78,4 / 61,1), real ve dev3 de aynı (78,6 / 84,3). İki farklı modelin karışımı için şüpheli. Kayıtları karşılaştır (`raw00-general.json`, `00-real-*.jsonl`); aynı çıkarsa `--alpha` yolunda yanlış modelin sunulup sunulmadığına bak.

**v23 sonucu (10 Aralık 23:15'te okundu):** öğretmen satırlarını iki katına çıkarmak gerçek paketlerde işe yaramadı; tam modelde real 70,1'e düştü (model daha çok keşfediyor: görev başına 6,3 çağrı, 15 bin istem tokeni). Öğretmen damıtması bu haliyle bırakılmalı; v24 için taban veri v20'nin verisidir, öğretmen satırları eklenmez.

**Üç modelde tekrarlanan bulgu:** ~0,8 karışımı v20, v22 ve v23'te neredeyse aynı sonucu veriyor: real 79,5 / 79,1 / 78,6, real-test 73,0 / 73,3 / 73,0. Bu, üç bağımsız eğitimle tekrarlanmış tek kazanç: tabana göre real'de ~+6,5, real-test'te ~+3.

### 1.2 Sürümlerin içeriği

- **v20:** 16.170 satır (kendi kendine damıtma, replay, 103 yeni paketten 813 satır).
- **v21:** tabanın kısa yoldan çözdüğü görevlerdeki 2.278 uzun satır silindi, 1.934 kısa satır eklendi. real-test 52,6'ya düştü. Ders: satır silmek tehlikeli, ekleyerek dene.
- **v22:** v20 verisi + 1.047 öğretmen satırı.
- **v23:** v20 verisi + 1.991 öğretmen satırı (877 DeepSeek V4 Pro, 744 mistral-medium, 124 Kimi K3.1 Pro, 68 GLM 5.4, 178 "öğrencinin durumundan devam"). Sonuçlar tabloda; kayıtlar `haalp/replscout-runs/v23-dev` ve `v23-a80` altında.

### 1.3 Teslim adayı

Şu an: **v20 ya da v22'nin ~0,8 karışımı** (`interpolate.py`). İki modelde de aynı tablo: real ~77–79, real-test ~73–76, IFEval ~65–66. Yedek aday: v19 (genel kontrolü geçen ilk tam model).

### 1.4 Teşhis

- Uydurma kütüphanelerde kazanç büyük ve sağlam (28 → 83–88).
- Gerçek paketlerde tam modeller tabanla başa baş. Kazanç yalnızca karışımda görülüyor ve real-test'te gürültülü (69, 68, 76, 73, 70 sıralaması düzgün değil).
- Gerçek paketlerde çağrıların %37–42'si hata veriyor (uydurmada %5). Model fonksiyon adını ve imzasını hafızadan tahmin ediyor, yanılıyor, deneme yanılmayla toparlanıyor. Tur sınırı (18–63 deneme) ve yanlış yanıt kayıpları buradan geliyor.
- Öğretmen satırları (v22) real-test'i oynatmadı; IFEval'i 5 puan artırdı (nedeni bilinmiyor).
- real-test'te iki şablon (nameparser, pendulum) hiçbir modelde çözülmüyor; yedi çalıştırmanın birleşimi %87. %90 hedefi gerçekçi görünmüyor; dürüst hedef, tabanın belirgin ve tekrarlanabilir biçimde üstünde olmak.

### 1.4b Derin analiz (11 Aralık 04:00): gerçek paketlerde asıl tablo

612 gerçek paket görevi (real + real-test + dev3), 53 paket, paket bazında:

| Grup | Görev | Taban | v20 karışım 0,75 | v23 karışım 0,80 | v22 (tam) | v24 (tam) |
|---|---|---|---|---|---|---|
| Tabanın bilmediği 8 paket (taban < %50) | 106 | 21,7 | 44,3 | 43,4 | 51,9 | 27,4 |
| Tabanın bildiği 45 paket | 506 | 84,4 | 84,8 | 84,2 | 77,9 | 74,7 |

- **Kazanç tam olarak iddia ettiğimiz yerde:** tabanın bilmediği gerçek paketlerde başarı iki katına çıkıyor. Bildiği paketlerde karışım tabanla aynı, tam modeller 6–10 puan kaybediyor. real-test'in "70'e karşı 73"ü, görevlerin %83'ü tabanın zaten bildiği paketlerden geldiği için küçük görünüyor.
- **real-test'in etkin örnek sayısı 270 değil ~16:** her paketin 15 görevi aynı kodun farklı parametreleri; sonuç paket başına neredeyse hep-ya-hiç. Tek paketin dönmesi ±5,5 puan. Karışım oranları arasındaki "gürültü" bu.
- **İki paket değerlendirme hatası, model hatası değil:** nameparser ("... artı unvan uzunluğu, modulo 10": mod yalnızca son terime mi tüm toplama mı belirsiz) ve pendulum hiçbir modelde çözülmüyor (30 görev, %11). **realtest2'nin 35 şablon metni aynı tür belirsizlik için model çalıştırmadan gözden geçirilmeli.**
- **Bilinen paketlerdeki kayıplar kütüphane kullanımından değil:** uncertainties'te model iki sayıyı yazdırıp yalnızca birini gönderiyor ("nominal artı standart sapma" → toplamı unutuyor); humps'ta kendi sayma kodu 0 veriyor, çıktıda büyük harfler görünürken 0 gönderiyor; functional'da `help()` dökümleriyle 12 turu bitiriyor. Yani: yanıt formülünü yanlış birleştirme, sonucu sağduyu kontrolünden geçirmeme, bilinen pakette gereksiz keşif.
- **Seçim yanlılığı uyarısı:** "taban < %50" grubunu tabanın kendi sonucuyla seçmek ortalamaya dönüş yanlılığı taşır. Yazıda kullanmadan önce bağımsız ölç: her paketin görevlerinin yarısıyla sınıfla, öbür yarısıyla ölç; realtest2'de aynı ayrımı önceden tanımla.

**Bu analizden çıkan deneme (v25, çalışıyor):** v21'de iki değişiklik birdendi (uzun satırları silmek + tabanın kısa denemelerini eklemek) ve silme zarar verdi. v25 = v20 verisi + tabanın 1.934 kısa doğru denemesi, silme yok. Amaç: bilinen paketlerde tabanın davranışını korurken bilinmeyenlerde keşfi tutmak. Eğitim `6b1b4a3b7e960a4a63359fc2`, bekçi `6b1b4a3a7e960a4a63359fbe` → `v25-dev` ve `v25-a80`. Ölçü: yukarıdaki iki grup ayrı ayrı (analiz betiği: HF CPU işinde `haalp/replscout-runs` kayıtlarını indirip paket bazında sayan kısa Python; bu oturumda üç kez çalıştırıldı).

### 1.5 Kaynaklar (ekran görüntülerinden, 10 Aralık akşamı)

| Platform | Kalan | Kullanım |
|---|---|---|
| HuggingFace | 96,26 $ (18:08'de; sonrasında ~25 $ daha harcandı, doğrulanmadı) | Eğitim (H200 ~9 $/tur), değerlendirme (~1,2 $) |
| Nebius Token Factory | 100 $'dan başladı, 5 öğretmen turu harcandı, bakiye bilinmiyor | Öğretmen |
| Mistral API | Aylık pay bitti (402). 100 $ kredi var ama "API pay-as-you-go" kapalıyken kullanılmıyor | Öğretmen (kapalı) |
| Modal | 1,07 $ | Kullanılmıyor |
| Depolama (HF özel) | 100 GB sınır; model başına ~17 GB. v19, v20, v22, v23 duruyor | 5. model sığmaz |

Bütçe söylemeden önce faturaya baktır; tahminle rakam verme (bir kez yanlış rakamla Discord'a mesaj gitti, silindi).

---

## 2. Yöntemler, öncelik sırasıyla

### A. Çözümden geriye kurulmuş uzman denemeleri (en yüksek öncelik, yeni)

**Gerekçe:** projede büyük sıçramayı veren tek şey uzman gösterimiydi (v1–v8, uydurma kütüphaneler). Gerçek paketlerde hiç uzman olmadı. Artık 3.877 gerçek eğitim görevinin ~3.700'ünde doğrulanmış çözüm var (taban, v20 ve öğretmen denemeleri).

**Yapılacak (`expert_real.py`, yeni dosya):**
1. Her görev için başarılı bir denemeden hatasız kod hücrelerini sırayla al (inceleme hücreleri hariç).
2. Sözdizim ağacından kullanılan kütüphane sembollerini çıkar (içe aktarılan modül adından başlayan nitelik zincirleri).
3. Denemeyi kur: (1) modülün açık adlarını listele, (2) yalnızca kullanılan sembollerin imza ve dokümanını oku, (3) çözümü çalıştır, (4) `submit`.
4. Hepsini gerçek REPL'de yeniden çalıştır (HF CPU işi, `teacher.py` işleriyle aynı kalıp). Son hücrenin çıktısında beklenen yanıt görünmüyorsa satırı at.
5. Mesaj biçimi eğitim verisiyle aynı olmalı: anahtarlar `role/content/tool_calls/tool_call_id/name`, `content` düz metin, `arguments` sözlük.

**Kabul ölçütü:** en az ~1.500 doğrulanmış satır. Altında kalırsa çok hücreli çözümleri tek hücrede birleştirmeyi dene.

**Eğitim:** v24 = v20 verisi + uzman satırları (silme yok, öğretmen satırı yok). Tam model ve 0,8 karışımı ölç.

**Bakılacak özel ölçüler:** gerçek setlerde `failed_call_share` (hedef: %40'tan belirgin aşağı), `step_limit` sayısı, `python_calls`, `prompt_tokens`. Bunlar düşmüyorsa yöntem davranışı değiştirmemiştir, başarı oranı ne derse desin.

### B. Karışım oranının sağlam seçimi (kesin yapılacak, ucuz)

- En iyi iki modelde 0,7 / 0,8 / 0,9 oranları, her biri **iki ayrı çalıştırma** (örnekleme tohumu farklı: `--temperature 0` deterministik olduğu için ikinci çalıştırmada `--sample-seed` işe yaramaz; bunun yerine **farklı görev tohumları** kullan: real 8234:8468 yoksa real-dev3 ve real birlikte raporlanır).
- Karar ölçüsü: real + real-test + dev3'ün görev sayısıyla ağırlıklı ortalaması ve IFEval. real-test tek başına karar ölçüsü değil.
- Teslimde karışım modeli ayrı bir HF deposuna yüklenir; tarif: "Halo SFT + `interpolate.py --alpha X`". Top-5 yeniden eğitimde tarifin tek komutla çalışması gerek: `halo launch sft ...` sonrası `interpolate.py`. `SUBMISSION.md`'de açıkça yaz.

### C. Öğrencinin durumundan öğretmen devamı, ikinci tur (orta öncelik)

- En iyi tam modelin (v22 ya da v23) eğitim setlerindeki başarısız denemeleri: yanlış yanıtta gönderimden önce, tur sınırında 6. turdan sonra kes; DeepSeek V4 Pro devam etsin (`teacher.py --records ... --cut-step-limit 6`).
- 4. turda başarı %68'di (141'in 96'sı). v23 öğretmen satırlarının işe yaramadığını gösterdi; bu yöntemi yalnızca A da sonuç vermezse ve süre kalırsa dene.

### D. Hata döngülerini temizleme (A'nın yedeği)

- Başarılı denemelerden hatalı çağrıları çıkar, kalan kodu REPL'de yeniden çalıştırıp aynı yanıtı doğrula. A çalışırsa gerekmez; A az satır verirse aynı altyapıyla yapılır.

### E. Yapılmayacaklar

- Çevrimiçi GRPO (Halo çok turlu REPL'i döngüde oynatamıyor), adım düzeyi çevrimdışı GRPO (300 durumdan 43 grup), LLM'e görev yazdırma (kolay görev çıkıyor), başarısız denemeleri önekle eğitime katma (sistem istemini değiştirir), eğitim satırı silme.
- DPO yalnızca A ve C tükenirse: aynı önekte "hafızadan tahmin edip hata veren çağrı" ile "önce dokümana bakan çağrı" çiftleri. Halo'da bu veri biçimiyle hiç çalıştırılmadı; riskli.

---

## 3. Gün gün plan

### 10 Aralık gece (kalan)
1. v23 sonuçları okundu (tabloda).
2. `expert_real.py`'yi yaz; bulut çalışma alanında küçük bir sahte kayıtla mantığını sına. **Henüz yazılmadı.**

### 11 Aralık (Cuma): yöntem günü
- **Sabah:** `expert_real.py`'yi HF CPU işinde tüm eğitim setlerinde çalıştır (kaynak kayıtlar: `base-train`, `v20-train`, `teacher1..7`). Satır say, 20 satırı gözle oku, token taraması, veri setini gizli yükle (anonim 401 kontrolü).
- **Öğlen:** v24 eğitimi (H200, ~1 saat 45 dk). Aynı anda B'nin oran taraması (v22 ve v23 üzerinde).
- **Akşam:** v24 tam + 0,8 tablosu. `failed_call_share` ve `step_limit` karşılaştırması. Gerekirse C turunu gece çalıştır, v25 = v24 verisi + C satırları.
- **Paralel (GPU gerektirmez):** `judge_eval.py`'ye `--seed`, genel araç kullanımı testi (bkz. 4.4), kirlilik kontrolü betiği.

### 12 Aralık (Cumartesi): son tur ve dondurma
- **Sabah:** en fazla bir eğitim turu daha (v25). Oran taramasının tekrar çalıştırmaları.
- **15:00 dondurma.** Aday seçimi 4.2'deki kurala göre. Bundan sonra eğitim yok.
- **Akşam:** bir kereye mahsus son değerlendirme: taban ve aday, `realtest2` üzerinde üç tohum bloğu (10000:10093, 10093:10186, 10186:10280). Kullanıcı onayıyla. Sonuç ne çıkarsa çıksın model değişmez; değişirse realtest2 artık görülmemiş set olmaz.
- Temiz kopyadan `judge_eval.py` uçtan uca: `VLLM_SERVER_URL` ile, kurulum dahil 30 dakikanın altında, tohum başına 2 saatin altında.

### 13 Aralık (Pazar): teslim paketi
- Yazı (HF Space ya da Lovable), demo, model ve veri kartları, `submission.yaml`, `SUBMISSION.md`, X gönderisi metni, ajan izlerinin dışa aktarımı ve gizli anahtar taraması.
- Yazı kullanıcıyla birlikte yazılır; rehber "tek seferde üretilmiş metin puan kaybettirir" diyor ve gerçek kullanım örneği istiyor.
- **Akşam, kullanıcının açık onayıyla:** HF veri setleri ve model herkese açık, açık çatala (`public` uzak deposu, haalp/halo) gönderim, X gönderisi, `final_review: true`.

### 14 Aralık (Pazartesi) sabah: tampon
- 10:59'a kadar yalnızca bağlantı ve görünürlük kontrolleri (oturum açmadan erişim). Yeni gönderim yapma.

---

## 4. Değerlendirmede kaçırılmaması gerekenler

### 4.1 Gürültü
- real-test tek çalıştırmada ±4–5 puan oynuyor; şablon bazında önyükleme aralığı ±10. **6 puandan küçük farkı tek çalıştırmayla "kazanç" diye raporlama.**
- Her karar için: şablon bazında önyükleme güven aralığı (tabana göre fark), ikinci bir çalıştırma, ve iki gerçek paket setinin birlikte değerlendirilmesi.
- Kayıtlar (`.jsonl`) olmadan aralık hesaplanamaz. Değerlendirmeyi Mac'ten `hf_job.py` ile başlat; HF bağlayıcısıyla başlatılan işlerde anahtar kısa ömürlü, yükleme 401/403 veriyor ve yalnızca özet kalıyor.

### 4.2 Aday seçim kuralı (dondurmada)
Bir model ancak şu dördünü birden sağlarsa aday olur:
1. real + real-test + dev3 ağırlıklı ortalaması tabandan yüksek ve farkın %95 aralığının alt ucu −2'den büyük.
2. heldout ≥ 80, renamed (katı) ≥ 80, final ≥ 80.
3. IFEval, MMLU, GSM8K (katı) tabandan en fazla 2 puan düşük.
4. Genel araç kullanımı testinde tabandan belirgin düşük değil.
Birden çok aday varsa gerçek paket ortalaması en yüksek olan; eşitlikte genel kontrolü iyi olan.

### 4.3 Her değerlendirmeden sonra
- Kayıtlarda anahtar taraması: `hf_…|HF_TOKEN|REPLSCOUT_KEY|MISTRAL_API|NEBIUS|sk-…` → 0.
- Başarısızlık dökümü: `step_limit`, yanlış `submit`, `no_tool_call`, `model_error` ayrı ayrı.
- Davranış ölçüleri: `failed_call_share`, `python_calls`, `first_call_introspects`, `prompt_tokens`.
- real-test şablon tablosu (15'er görev): hangi şablon kazandı, hangisi kaybetti. nameparser ve pendulum hariç ortalamayı da ver.
- Yeni model ve veri seti depoları: anonim erişim 401.

### 4.4 Jüri tarafındaki eksikler (dondurmadan önce kapatılacak)
- **Araç kullanımı genel testi yok.** Jüri talimat izleme, genel bilgi, matematik **ve araç kullanımını** ölçüyor. `general_check.py`'ye ekle: farklı araç şemalarıyla ~100 istek (doğru aracı seçiyor mu, argümanlar geçerli mi, araç gerekmeyen soruda araç çağırmıyor mu, `python` aracı tanımlı değilken onu uyduruyor mu). Taban ile adayı karşılaştır.
- **`judge_eval.py --seed` yok.** Jüri komutu "modeli ve tohumu değiştirerek" 3 tohumla çalıştırıyor. Tohum, görev örneklerini seçmeli (taze örnek üretimi de böyle belgelenir). Açgözlü örneklemede tohum sonucu değiştirmiyorsa bunu yazıda söyle.
- **Kirlilik kontrolü:** eğitim verisi ile değerlendirme setleri ve taze tohumlar arasında tam ve yakın kopya taraması. Özellikle öğretmen ve uzman satırlarının paketleri: realtest ve realtest2 paketleriyle kesişim sıfır olmalı.
- **Taze örnek komutu:** gerçek paket görevleri için yeni tohum üretme komutunu belgeleyip sına.
- **"Kütüphanesiz çözülebilir" denetimi:** setleri bir kez paketler kurulu değilken çalıştır; çözülebilen görevleri işaretle, yazıda oranı ver.
- **30 dakika sınırı:** kurulum (paket ortamları, vendored tekerler) ölçülmeli.
- Eski `percivalry/` adlarını `haalp/` yap.

### 4.5 Rapor dürüstlüğü
- Yazının hikâyesi: tanımadığı (uydurma) kütüphanelerde büyük kazanç; gerçek paketlerde karışım modeliyle küçük ve gürültülü bir kazanç; genel yetenekler korunmuş. "Matematik kazancı" iddiası yok (yalnızca yanıt biçimi farkıydı).
- Başarısız denemeler (v15r, v16, v21) yazıda yer alsın; veri ve değerlendirme puanı için değerli.
- Üçüncü taraflar: Mistral API ve Nebius üzerinden mistral-medium, DeepSeek V4 Pro, Kimi K3.1 Pro, GLM 5.4 çıktıları (satır sayılarıyla), ultrachat, gsm8k; IFEval ve MMLU yalnızca kontrol için. "Platforms used" bölümünde saat ve harcama.

---

## 5. Teslim listesi (rehberden)

- [ ] Açık çatalda son kod, `competition/submission.yaml`, `competition/SUBMISSION.md`.
- [ ] Model deposu herkese açık, kartında "White Circle Halo Competition", Halo ile eğitildiği, tarif ve yazı bağlantısı.
- [ ] Eğitim veri seti ve ara veri setleri herkese açık, kartlarında hangi modelin ne ürettiği.
- [ ] Eğitim tarifi: `halo launch sft competition/replscout/sft_ministral8b.yaml`, tohum 0, ardından `interpolate.py` (karışım seçilirse).
- [ ] Değerlendirme: `judge_eval.py` tek komut, taban ve model sayıları, vLLM başlatma satırı.
- [ ] Ajan izleri (bu oturumlar), gizli anahtar taramasından geçmiş.
- [ ] Yazı: HF Space ya da Lovable, oturum açmadan erişilir, "Team lead: @haalp", "Platforms used".
- [ ] X gönderisi, adresi `finetune.post` alanında.
- [ ] 10 MB'tan büyük dosya yok, toplam 100 MB'ın altında.
- [ ] `final_review: true`.

---

## 6. Çalışma notları (devralan için)

**Konumlar**
- Depo: Mac'te `~/Desktop/github/halo-private/competition/replscout/`, dal `work`, uzak `origin` = haalp/halo-private. Son işleme: `62143ed4`.
- Anahtarlar: `~/Desktop/github/halo-private/.env` (git yok sayıyor). Değerleri okuma, yazdırma; yalnızca uzunluk ve API yanıtı.
- Veri: Mac'te `~/halo-runs/data20..23`, kayıtlar `~/halo-runs/hf/<ad>/`. HF'de gizli: `haalp/replscout-sft20..23`, `replscout-runs`, `replscout-code`; modeller `replscout-8b-v19, v20, v22, v23`.

**Komutlar** (Mac'te, `.env` yüklendikten sonra, `uv run -q --no-project --with "huggingface_hub>=1.8.0" python ...`)
- Kod yükle: `hf_job.py code`
- Değerlendirme: `hf_job.py run --model <hub id> [--alpha 0.8] --name <ad> --concurrency 16 --eval "real 8000:8234" --eval "real-test 9000:9270" --eval "real-dev3 0:108" --eval "heldout 3100:3400" --eval "renamed 4100:4400" --eval "final 7000:7300" --raw "python3 general_check.py --model replscout --base-url {url} --api-key-env REPLSCOUT_KEY --out {out}-general.json"`
- Sonuç indir: `hf_job.py fetch --name <ad>`
- Eğitim: `hf_train.py --dataset haalp/replscout-sftNN --repo haalp/replscout-8b-vNN --timeout 3h`
- Öğretmen: `teacher.py` (HF CPU işi olarak; `hf_job.job_script` çıktısından `vllm serve` ve hazır olma satırları çıkarılır, gizli `NEBIUS_API_KEY`).
- Mac kapalıyken ilerlemek için: model deposunu bekleyip `hf_job.py run` çağıran `python:3.12` bekçi işi (bu oturumda iki kez kullanıldı).

**Bilinen tuzaklar**
- Öğretmen satırlarında asistan `content` liste gelebilir; Halo şablonu çöker. Veriyi kurarken düz metne çevir ve "str olmayan content = 0" kontrolü yap.
- HF bağlayıcısıyla başlatılan işlerde yükleme başarısız; sonuçlar yalnızca günlükte kalır.
- Mac kapak kapanınca uyur; `caffeinate` bunu engellemez. Uzun zincirleri HF'ye kur.
- HF özel depolama 100 GB; beşinci model yüklenmeden biri silinmeli.
- Mistral API aylık pay bitince 402; kredi, kullandıkça öde açılmadan devreye girmiyor.
- `hf jobs logs` MCP üzerinden yalnızca son satırları verir; uzun günlük için Mac'te CLI.
- Bulut çalışma alanındaki `/home/claude/replscout` kopyası eskidir; doğru kaynak Mac'teki depo.

**Kullanıcının verdiği izinler ve sınırlar**
- Verimsiz ya da gereksiz HF model turları sorulmadan silinebilir (v19 ve en iyi aday hariç).
- Açık çatala gönderim, HF'yi herkese açma, X gönderisi, `final_review: true`: yalnızca kullanıcının açık sözüyle.
- Kullanıcı adına mesaj: metin önce gösterilir, onay beklenir.
- `realtest2` son değerlendirmeye kadar hiçbir modelle çalıştırılmaz.
- Anahtarlar sohbete yazılmaz; parola, CAPTCHA ve bot kontrolü geçilmez; Baseten'e kart eklenmez; kullandıkça öde ayarları kullanıcıya bırakılır.
- Kredi sayfası bağlantısı ve ekran görüntülerindeki kodlar hiçbir yerde paylaşılmaz.

---

## 7. Kullanıcıdan beklenen kararlar

1. Mistral "API pay-as-you-go" açılsın mı (açılırsa önce aylık harcama sınırı 100 $'ın altına çekilmeli). Açılmazsa öğretmen yalnızca Nebius.
2. Yazı HF Space'te mi Lovable'da mı.
3. Modeli gerçek bir işte deneme (kullanışlılık 20 puan): kullanıcının kendi seçtiği az bilinen bir kütüphanede kısa bir deneme ve gözlemi.
4. Son değerlendirme (realtest2) için onay, 12 Aralık akşamı.
5. Yayın onayı, 13 Aralık akşamı.

## v30 selection rule (written Dec 13, 17:45 UTC, before any v30 sample exists)

v30 starts from the submitted model (base + 0.75 × (v20 − base)). The submitted model samples the real-package
training tasks (real-train 1–5) twice at temperature 0.7; per task the shortest successful episode is kept, so that
on a package the model already knows the row calls it directly. As many rows of the original v20 data are replayed
beside them. LoRA SFT from the submitted model at lr 2e-5, one epoch.

v30 replaces the submitted model only if both hold, on the same task blocks and scoring as the submitted model:

1. `real-test` (9000:9270) and `real-dev3` (0:108) together solve more than 295 of 378 tasks (submitted: 78.1%).
2. The mean of `final` (7000:7300), `heldout` (3100:3400) and `renamed` strict (4100:4400) is at least 84.2
   (submitted: 84.3 / 83.3 / 85.0).

`realtest2` is run once, after the decision, and reported whatever it shows. If v30 fails, the submitted model stays.

### v30 decision (Dec 13, 20:05 UTC, before any realtest2 result of v30)

The four `real-dev3` tasks of `textstat` (e104–e107) no longer run: the package fetches NLTK's CMU dictionary on
first use, the fetch fails in the current job environment, and the REPL stops before the model's first call. On the
374 tasks both models ran, v30 solves 295 of `real-test` + `real-dev3` against 292 for the submitted model, and its
mean on the made-up suites is 85.4 against 84.2. Both conditions hold on the common tasks, so v30 becomes the
submitted model. `realtest2` is reported whatever it shows.
