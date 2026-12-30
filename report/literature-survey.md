# Sınır taraması: LLM'lerde seyrek bellek ve pekiştirme (uyku)

Tarih: 2026-11-01
Soru: Deney 01-02'den sonra açık kalan parça "saklananı genelleyen bilgiye dönüştürme" (pekiştirme, uyku). Bu alanda ne yapılmış, ne açık?

Not: "Bulamadım" ile "yok" aynı şey değil. Tarama birkaç kapsamlı arama ve iki birincil kaynağın (Google uyku makalesi, Lee ve ark. özeti) okunmasıyla sınırlı.

## Özet

- "LLM'lerin uykusu yok" gözlemi artık geçerli değil: Mayıs ve Haziran 2026'da iki grup "dil modelleri uykuya ihtiyaç duyar" başlıklı makale yayımladı.
- Seyrek bellekle unutmayı azaltma ve "nereye yazılacağını seçme" de yapılmış (Meta 2025, Michigan 2026).
- Açık görünen en net soru: seyrek bellekte tutulan ya da uykuda pekiştirilen **yeni bilgi, modelin eski bilgisiyle birleştirilerek akıl yürütmede kullanılabiliyor mu?** İncelediğimiz yöntemlerin hiçbiri bunu ölçmüyor.

## Dolu alanlar

### 1. Seyrek bellekle unutmayı azaltma

| Çalışma | Ne yapıyor | Ne ölçüyor |
|---|---|---|
| Lin ve ark. (Meta FAIR, UC Berkeley), Ekim 2025 | Bellek katmanı: her adımda 1-10M yuvadan ~10k aktif. Yalnızca yeni verinin genel veriden çok daha sık kullandığı yuvalar (TF-IDF) güncelleniyor. | Bilgi soruları. NaturalQuestions düşüşü: tam ince ayar %89, LoRA %71, seyrek bellek %11. |
| Goyal, Kanchi, Shah, Gupta (Michigan), Nisan 2026 | KL tabanlı yuva seçimi: arka plana göre sürpriz yaratan token'lar öncelikli. Qwen-2.5-0.5B'ye uyarlanmış açık kaynak hat. | Yeni bilgi öğrenme, tutulan becerilerde az kayıp. |
| Gupta ve ark., Mayıs 2026 | Aynı yöntemin LoRA ve tam ince ayarla karşılaştırması. | MedMCQA'da +2.5 puan; WikiText ve TriviaQA'da ~1 puan içinde (ikincil özetten, doğrulanmadı). |

### 2. Uyku: hızlıdan yavaşa aktarma ve rüya

**Behrouz, Hashemi, Javanmard, Mirrokni (Google), "Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories"**, arXiv Haziran 2026 (OpenReview'da Eylül 2025'ten beri).
- Mimari: farklı hızlarda güncellenen MLP blokları zinciri (Nested Learning'deki Continuum Memory System). Attention en hızlı ve en kırılgan bellek, sonraki bloklar daha yavaş ve kararlı.
- Pekiştirme ("knowledge seeding"): hızlı bloğun bilgisi, yavaş bloğa eklenen yeni bir düşük ranklı uzmana on-policy damıtma ve RL tabanlı taklitle aktarılıyor; ardından hızlı blok sıfırlanıyor ("sinaptik budama").
- Rüya: model göreve bağlı sentetik veri üretiyor. MoE yönlendiricisinde rastgele uzman seçerek alakasız bilgiyi bilerek karıştırıyor. Rüyaları gradyan normuna göre seçiyor, görev metriğini iyileştirenleri tutuyor (SEAL / ReST-EM).
- Testler: sınıf-artımlı öğrenme, uzun bağlam (BABILong 10M token'a kadar), sürekli çeviri, matematik (AIME, HMMT), SQuAD bilgi ekleme, ARC.
- **Eksikler:** çok adımlı ya da birleştirmeli kullanım testi yok ("multi-hop", "compositional" hiç geçmiyor). Bilgi ekleme testi, metindeki bilgiyi bağlamsız sormak, yani hatırlamaya yakın. Kendi deneyleri için standart unutma ölçümü yok. Açık bir sınırlılık bölümü yok. Aynı adım sayısında SFT'den 4 kat pahalı.

**Lee, McLeish, Goldstein, Fanti, "Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference"**, Mayıs 2026.
- KV önbelleği silinmeden önce bağlam, çevrimdışı tekrarlı geçişlerle SSM bloklarındaki hızlı ağırlıklara öğrenilmiş yerel bir kuralla yazılıyor. Kalıcı taban ağırlıklar değil, hızlı ağırlıklar güncelleniyor.
- Sentetik görevler (hücresel otomat, çok adımlı graf erişimi) ve matematik. Uyku uzadıkça, en çok derin akıl yürütme gerektiren örneklerde kazanç.

### 3. Bağlamı ve deneyimi ağırlığa çevirme

- Bağlam damıtma (2022) ve SEAL (MIT, 2025; Google makalesi bunun üstüne kuruyor).
- Ajanlarda gece LoRA ile pekiştirme ve bağlam sıkıştırma karşılaştırması: 3 döngü sonra bilginin %80.4'ü ile %36.8'i korunuyor (2605.24657, doğrulanmadı).
- SuRe: sürprize göre önceliklendirilmiş tekrar (Kasım 2025).

### 4. Bilinen sorun: eklenen bilgi akıl yürütmeye yayılmıyor

- Bilgi düzenleme: düzenlenen bilgi tek adımlı sorularda çalışıyor, çok adımlı sorularda sıklıkla başarısız. Eski bilginin kalıntısı modeli eski cevaba geri çekebiliyor (KELE, EMNLP 2025 Findings; DecKER 2025; MQuAKE çizgisi).
- Çözüm denemeleri: PropMEND (2025), CoT2Edit (Nisan 2026), "Memorizing is not enough" (2025).
- Mekanizma ipucu: iki adımlı gizli akıl yürütmede bilgi derinliğe bağlı saklanıyor; erken katmanlardaki bilgi, ikinci adımın gerektiği derinlikte hazır olmuyor (DiscoLoop; Back Attention 2025).

## Açık görünen alanlar

1. **Yeni bilgi eski bilgiyle birleşiyor mu?** (en net boşluk) Ne seyrek bellek makaleleri ne uyku makaleleri, yeni öğrenilen bir bilginin modelin eski bilgisiyle iki adımda birleştirilmesini ölçüyor. Hipotezimiz: bellek katmanı belirli bir derinlikte durduğu için oraya yazılan bilgi ikinci adımda kullanılamayabilir; ayrıca seyrek saklama paylaşımı azalttığı için genelleme zayıf (Deney 01-02).
2. **Şemaya bağlı pekiştirme hızı.** Beyinde mevcut şemayla uyumlu yeni bilgi bir gecede pekişiyor, uyumsuz bilgi yavaş (Tse ve ark. 2007). ML tarafında karşılığını bulamadık. Michigan'ın KL seçimi sürprizi "nereye yazılacak" için kullanıyor, "ne zaman ve ne hızla pekiştirilecek" için değil.
3. **Yeniden pekiştirme (reconsolidation).** Hatırlanan anının yeniden değiştirilebilir hale gelmesi. ML karşılığını bulamadık; daha spekülatif.
4. **Ölçüm boşluğu.** 2026 pekiştirme çalışmalarının çoğu yalnızca korunmayı ölçüyor. Yeni bilginin genellenmesini ve eski becerilerin korunmasını birlikte ölçen ortak bir test görünmüyor.

## Bizim deneylerle bağlantı

- Deney 01-02: seyrek saklama unutmayı azaltıyor ama genellemeyi zayıflatıyor. Meta ve Michigan unutma tarafını LLM'de doğrulamış; genelleme tarafına bakmamışlar.
- Gözlem: Google rüyada alakasız uzmanları bilerek karıştırıyor. Deney 02'de karışmayı zarar olarak gördük. Beyindeki karşılığı: uyanıkken ayır (pattern separation), uykuda karıştır (REM'de bütünleştirme).

## Deney 03 önerisi

Sentetik bir dünyada (uydurma kişiler, şehirler, ilişkiler) küçük bir transformer ön eğitilir. Sonra yeni bilgiler sırayla öğretilir:
- (a) tüm ağırlıklara yazarak,
- (b) yalnızca seyrek bir bellek katmanındaki ilgili yuvalara yazarak,
- (c) (b) + basit bir uyku: seyrek bellekten yoğun ağırlıklara aktarma.

Ölçümler: tek adımlı hatırlama, yeni + eski bilginin iki adımda birleştirilmesi, eski bilginin korunması.
Hipotez: (b) unutmayı azaltır ama iki adımı zayıflatır; soru, (c)'nin iki adımı geri getirip getirmediği.

## Kaynaklar

Seyrek bellek
- [Continual Learning via Sparse Memory Finetuning (Lin ve ark., 2025)](https://arxiv.org/abs/2510.15103)
- [Improving Sparse Memory Finetuning (Goyal ve ark., 2026)](https://arxiv.org/abs/2604.05248)
- [Sparse Memory Finetuning as a Low-Forgetting Alternative to LoRA and Full Finetuning (2026)](https://arxiv.deeppaper.ai/papers/2605.03229v1)

Uyku ve pekiştirme
- [Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories (Behrouz ve ark., 2026)](https://arxiv.org/html/2606.03979)
- [Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference (Lee ve ark., 2026)](https://arxiv.org/abs/2605.26099)
- [SuRe: Surprise-Driven Prioritised Replay for Continual LLM Learning (2025)](https://arxiv.org/pdf/2511.22367)
- [Beyond Inference-Only Deployment: Weight-Based Consolidation vs Cascading Compaction (2026)](https://arxiv.org/pdf/2605.24657)
- [MIRROR: Complementary Encoding and Reconstructive Consolidation (ICLR 2026)](https://www.iclr.cc/virtual/2026/10021270)

Eklenen bilginin akıl yürütmeye yayılması
- [DecKER: Decoupling Reasoning and Knowledge Injection (2025)](https://arxiv.org/pdf/2506.00536)
- [KELE: Residual Knowledge Erasure for Multi-hop Editing (EMNLP 2025 Findings)](https://aclanthology.org/2025.findings-emnlp.1334.pdf)
- [Knowledge Editing for Multi-Hop QA Using Semantic Analysis (IJCAI 2025)](https://www.ijcai.org/proceedings/2025/0916.pdf)
- [PropMEND: Hypernetworks for Knowledge Propagation (2025)](https://arxiv.org/pdf/2506.08920)
- [CoT2Edit (2026)](https://arxiv.org/html/2604.05540)
- [Back Attention: Multi-Hop Reasoning in LLMs (2025)](https://arxiv.org/pdf/2502.10835)
- [DiscoLoop](https://www.catalyzex.com/paper/discoloop-looping-discrete-embeddings-and)

Sinirbilim ve uyku esinli yöntemler
- [Why the Brain Consolidates: Predictive Forgetting for Optimal Generalisation (2026)](https://arxiv.org/html/2603.04688v1)
- [Learning to Forget: Sleep-Inspired Memory Consolidation (SleepGate, 2026)](https://arxiv.org/html/2603.14517)
- [SCM: Sleep-Consolidated Memory with Algorithmic Forgetting (2026)](https://arxiv.org/html/2604.20943v1)
- [Differential roles of sleep spindles and slow oscillations](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6053241/)

Bu taramada yeniden doğrulanmayan arka plan: SEAL (MIT 2025), Synthetic Continued Pretraining / EntiGraph (Stanford 2024), Active Reading (Meta 2025), Titans (Google 2025), MQuAKE ve RippleEdits (2023), Tse ve ark. 2007 (şema), Tamamlayıcı Öğrenme Sistemleri (McClelland ve ark. 1995).
