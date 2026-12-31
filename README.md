# Milyonus-Calcuta STT Yardımcı Kod Paketi

> **English summary:** Open-source Turkish speech-to-text (STT) utility modules from Milyonus-Calcuta: Turkish text normalization for WER/TTS (`turkish_text`), G.711 / narrowband telephone channel simulation (`ses_kanali`), long-audio and loop-safe Whisper transcription (`yaziya_dok`), CTranslate2 Whisper inference (`stt_hizli`), VAD-based end-of-speech detection and evaluation (`konusma_sonu`, `soz_sonu_olcum`), and Whisper fine-tuning data preparation (`stt_egitim`). Licensed under Apache-2.0.

Türkçe konuşma tanıma (STT) ve sesli asistan hatları için ortak Python modüllerini içerir. Model ağırlıkları bu pakette yer almaz; Türkçe STT modeli ayrı olarak Hugging Face üzerinde ([milyonus/Milyonus-Calcuta-STT-Turkish](https://huggingface.co/milyonus/Milyonus-Calcuta-STT-Turkish)) yayımlanır.

## Paket düzeni

- [shared/turkish_text.py](shared/turkish_text.py): Türkçe metin normalizasyonu (WER/CER öncesi ve TTS okunuşu için; yalnızca standart kütüphane)
- [shared/ses_kanali.py](shared/ses_kanali.py): Telefon kanalı simülasyonu (8 kHz, 300–3400 Hz, G.711 μ-law, isteğe bağlı gürültü / paket kaybı / kaba kodek bozulması)
- [shared/yaziya_dok.py](shared/yaziya_dok.py): `transformers` Whisper `pipeline` ile yazıya dökme (30 sn üstü kayıt desteği ve tekrar döngüsü koruması)
- [shared/stt_hizli.py](shared/stt_hizli.py): Whisper ağırlıklarını CTranslate2 ile hızlı çalıştırma
- [shared/konusma_sonu.py](shared/konusma_sonu.py): VAD olasılıklarından konuşma başlangıcı, taslak ve söz sonu kararı
- [shared/soz_sonu_olcum.py](shared/soz_sonu_olcum.py): Söz sonu kararının kesme oranı ve gecikme ölçümü
- [shared/stt_egitim.py](shared/stt_egitim.py): Common Voice temizleme, kısa kayıt paketleme ve telefon artırması
- [shared/eval_sets/tr_zor_test.tsv](shared/eval_sets/tr_zor_test.tsv): 94 zor Türkçe normalizasyon örneği
- [shared/eval_sets/KAYNAKLAR.md](shared/eval_sets/KAYNAKLAR.md): `eval_sets/` içindeki dış kaynak bilgisi ([freya_char_vocab.json](shared/eval_sets/freya_char_vocab.json), [freya_LICENSE.txt](shared/eval_sets/freya_LICENSE.txt))

## Kurulum

Modüller `shared/` altında bulunur ve birbirini düz adla içe aktarır. Paket kökünden çalıştırırken `PYTHONPATH=shared` verin (veya `sys.path`'e `shared` ekleyin).

Temel kurulum (`numpy` gerektiren ses işlevleri ve testler için):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU / Whisper / CTranslate2 ile çıkarım için (`yaziya_dok` ve `stt_hizli`):

```bash
pip install torch transformers ctranslate2
# CUDA 13 kullanan ortamlarda CTranslate2 için ek olarak:
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

Ayrıntılar için [requirements.txt](requirements.txt) dosyasına bakın.

## Kullanım örnekleri

Aşağıdaki örnekler paket kökünden `PYTHONPATH=shared` ile çalıştırılabilir.

### 1. `turkish_text`: Türkçe metin normalizasyonu

```python
from turkish_text import expand_for_tts, fit_charset, normalize_for_wer

print(expand_for_tts("Fiyat 100 TL'ye çıktı."))
# Fiyat yüz liraya çıktı.

print(normalize_for_wer("Toplantı 14:30'da!"))
# toplantı on dört otuzda

print(fit_charset("Harika, bu iyi!"))
# Harika, bu iyi.
```

### 2. `ses_kanali`: Telefon kanalı simülasyonu

```python
import numpy as np
from ses_kanali import telefon_kanali

sr = 16000
t = np.arange(sr, dtype=np.float32) / sr
x = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

temiz_hat = telefon_kanali(x, sr=sr)
zor_hat = telefon_kanali(
    x, sr=sr, kodek="amr_benzeri", gurultu_snr_db=15, paket_kaybi=0.03, tohum=0
)
print(temiz_hat.shape, temiz_hat.dtype, zor_hat.shape)
```

### 3. `yaziya_dok`: Whisper pipeline ile yazıya dökme

`GK_CANLI` ayarı `no_repeat_ngram_size=12` ile kod/IBAN okurken oluşabilen tekrar döngüsünü kırar; 30 sn'den uzun kayıtlar otomatik olarak `return_timestamps=True` ile tek tek işlenir.

```python
import torch
from transformers import pipeline
from yaziya_dok import GK_CANLI, yaziya_dok

asr = pipeline(
    "automatic-speech-recognition",
    model="milyonus/Milyonus-Calcuta-STT-Turkish",
    dtype=torch.float16,
    device=0,
)
# diziler: 16 kHz mono float32 numpy dizileri listesi
metinler = yaziya_dok(asr, diziler, batch=8, gk=GK_CANLI)
```

### 4. `stt_hizli`: CTranslate2 ile hızlı Whisper çıkarımı

```python
from stt_hizli import HizliSTT, cevir

model_adi = "milyonus/Milyonus-Calcuta-STT-Turkish"
ct2_klasor = cevir(model_adi, "./turbo_tr_v1_ct2", nicem="float16")
stt = HizliSTT(ct2_klasor, model_adi, aygit="cuda", nicem="float16", isin=2)

# dizi16: 16 kHz mono float32 numpy dizisi (en çok 30 sn)
metin = stt(dizi16)
```

### 5. `konusma_sonu`: VAD olasılıklarından söz sonu kararı

```python
from konusma_sonu import KonusmaSonu, metin_hazir_sn

ks = KonusmaSonu(pencere_sn=0.1)
olasiliklar = [0.9] * 10 + [0.0] * 10  # 1 sn konuşma, 1 sn sessizlik
olaylar = [(round((i + 1) * 0.1, 1), o) for i, p in enumerate(olasiliklar) for o in ks.ilerle(p)]
print(olaylar)
# [(0.1, 'basladi'), (1.2, 'taslak'), (1.7, 'bitti')]

print(metin_hazir_sn(bekleme_sn=0.7, stt_sn=0.4))
# 0.7
```

### 6. `soz_sonu_olcum`: Söz sonu ayarlarının ölçümü

```python
from soz_sonu_olcum import oynat, ozetle

# 1 sn konuşma, 0,5 sn duraklama, 1 sn konuşma, 2 sn sessizlik (0,1 sn pencereler)
soz = [0.9] * 10 + [0.0] * 5 + [0.9] * 10 + [0.0] * 20
sonuc = oynat(soz, son_sn=2.5, pencere_sn=0.1, varsayilan_sn=0.7)
print(sonuc)
print(ozetle([sonuc], konusma_sn=2.5))
```

### 7. `stt_egitim`: Kısa kayıt paketleme ve telefon artırması

```python
import numpy as np
from stt_egitim import artir, paket_metni, paketle

kayitlar = [
    {"yol": "a.wav", "metin": "Merhaba.", "sure_sn": 2.0, "konusmaci": "k1"},
    {"yol": "b.wav", "metin": "Sipariş durumunu öğrenmek istiyorum.", "sure_sn": 3.5, "konusmaci": "k1"},
]
paketler = paketle(kayitlar, azami_sn=28.0, tek_orani=0.0, tohum=0)
print([paket_metni(p) for p in paketler])

x = np.zeros(16000, dtype=np.float32)
y = artir(x, np.random.default_rng(0), olasilik=1.0)
print(y.shape, y.dtype)
```

## Testler

Paket kökünden:

```bash
python3 -m unittest discover -s shared -v
```

- `numpy` kuruluysa ses işleme testleri çalışır; kurulu değilse atlanır.
- Sistemde `ffmpeg` kuruluysa G.711 μ-law çıktısı `ffmpeg` ile karşılaştırılır; yoksa o test atlanır.
- `shared/test_stt_egitim.py` içindeki `test_test_cumleleri`, bu pakette yer almayan `senaryolar.tsv` dosyasını gerektirir ve dosya yoksa atlanır.

## Sınırlar

- **`turkish_text`**: Bağlama göre okunuşu değişen bazı kısaltmalar, yaygın kişi adlarından önceki sıra sayıları (ör. "2. Mehmet") ve bağlam kelimesi içeren ama sayı olarak okunması gereken ifadeler (ör. "kodu 1500 kişi kullandı") hatalı açılabilir.
- **`ses_kanali`**: G.711 μ-law ve 300–3400 Hz bant sınırlaması benzetimdir; gerçek telefon görüşmesindeki yankı, gecikme dalgalanması (jitter) ve gerçek mobil kodeklerin (AMR-NB/WB, Opus) yerini tutmaz.
- **`stt_hizli`**: En çok 30 sn'lik kayıtları destekler; CUDA 13 ortamlarında CTranslate2 için ek CUDA 12 kitaplıkları gerekir.
- **`konusma_sonu` / `soz_sonu_olcum`**: Varsayılan bekleme süreleri (0,7 sn genel, 1,5 sn sabırlı) okuma konuşması kayıtları üzerinden belirlenmiştir; doğal telefon konuşmalarında ayrıca ayarlanmalıdır.

## Lisans

Bu paket **Apache-2.0** lisansı altındadır ([LICENSE](LICENSE)). Üçüncü kişi atıfları [NOTICE](NOTICE) ve [shared/eval_sets/KAYNAKLAR.md](shared/eval_sets/KAYNAKLAR.md) dosyalarında yer alır.
