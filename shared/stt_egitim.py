"""STT eğitim verisi yardımcıları: Common Voice'u temizleme, kısa kayıtları paketleme, telefon artırması.

cv_oku, paketle ve test_cumleleri yalnızca standart kütüphane ister; artir ve paket_sesi numpy ister.
"""

import csv
import os
import random
from collections import Counter, defaultdict

from turkish_text import normalize_for_wer

ARA_SN = 0.3   # paketteki iki cümle arasındaki sessizlik


def _tsv(yol):
    # Cümlelerde tek başına tırnak var: tırnak işleme kapalı olmalı, yoksa satırlar birleşir
    with open(yol, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def test_cumleleri(shared, cagri_seti, ek=()):
    """Eğitime girmemesi gereken cümleler (normalize). `ek`: FLEURS test/doğrulama ve Freya-TR-Eval."""
    metinler = list(ek)
    for yol in (os.path.join(shared, "eval_sets", "tr_zor_test.tsv"), os.path.join(cagri_seti, "senaryolar.tsv")):
        metinler += [s["metin"] for s in _tsv(yol)]
    return {normalize_for_wer(m) for m in metinler} - {""}


def cv_oku(klasor, yasak, konusmaci_tavani=1000):
    """(egitim, dogrulama, dokum). Eğitim = validated.tsv eksi resmî dev/test konuşmacıları."""
    dev, test = _tsv(os.path.join(klasor, "dev.tsv")), _tsv(os.path.join(klasor, "test.tsv"))
    sureler = {s["clip"]: float(s["duration[ms]"]) / 1000 for s in _tsv(os.path.join(klasor, "clip_durations.tsv"))}
    ayrilan = {s["client_id"] for s in dev + test}
    dokum, gorulen, sayac = Counter(), set(), Counter()

    def kayit(s):
        return {"yol": os.path.join(klasor, "clips", s["path"]), "metin": " ".join(s["sentence"].split()),
                "sure_sn": sureler.get(s["path"], 0), "konusmaci": s["client_id"]}

    def neden(k):
        n = normalize_for_wer(k["metin"])
        if not 3 <= len(k["metin"]) <= 300 or not n:
            return "metin uzunluğu"
        if not 1 <= k["sure_sn"] <= 28:
            return "süre"
        if len(n) / k["sure_sn"] > 30:
            return "sese göre metin çok uzun"
        if n in yasak:
            return "test cümlesi"

    # Aynı cümleyi başka biri de okumuş olabilir; eğitime girerse doğrulama kaybı iyimser çıkar
    dev_cumle = {normalize_for_wer(s["sentence"]) for s in dev}
    egitim = []
    satirlar = _tsv(os.path.join(klasor, "validated.tsv"))
    random.Random(0).shuffle(satirlar)   # tavan, konuşmacının rastgele kayıtlarını tutsun
    for s in satirlar:
        k = kayit(s)
        anahtar = (k["konusmaci"], normalize_for_wer(k["metin"]))
        sebep = ("dev/test konuşmacısı" if k["konusmaci"] in ayrilan else neden(k) or
                 ("doğrulama cümlesi" if anahtar[1] in dev_cumle else
                  "tekrar" if anahtar in gorulen else
                  "konuşmacı tavanı" if sayac[k["konusmaci"]] >= konusmaci_tavani else None))
        dokum[sebep or "alındı"] += 1
        if not sebep:
            gorulen.add(anahtar)
            sayac[k["konusmaci"]] += 1
            egitim.append(k)
    test_kisi = {s["client_id"] for s in test}
    dogrulama = [k for k in map(kayit, dev) if k["konusmaci"] not in test_kisi and not neden(k)]
    return egitim, dogrulama, dict(dokum)


def paketle(kayitlar, azami_sn=28.0, tek_orani=0.3, tohum=0):
    """Aynı konuşmacının kısa kayıtlarını `azami_sn` uzunluğa kadar birleştirir; liste listesi döndürür.

    Whisper her girdiyi 30 sn'ye tamamlar: 4 sn'lik kayıt, 28 sn'lik kadar hesap ister. Çağrıdaki ifadeler
    kısa olduğu için kayıtların `tek_orani` kadarı tek başına kalır. Konuşmacısı bilinmeyen kayıt birleştirilmez.
    """
    rng = random.Random(tohum)
    paketler, gruplar = [], defaultdict(list)
    for k in kayitlar:
        if k["konusmaci"] is None or rng.random() < tek_orani:
            paketler.append([k])
        else:
            gruplar[k["konusmaci"]].append(k)
    for grup in gruplar.values():
        rng.shuffle(grup)
        paket, sure = [], 0.0
        for k in grup:
            if paket and sure + ARA_SN + k["sure_sn"] > azami_sn:
                paketler.append(paket)
                paket, sure = [], 0.0
            sure += k["sure_sn"] + (ARA_SN if paket else 0)
            paket.append(k)
        paketler.append(paket)
    rng.shuffle(paketler)
    return paketler


def paket_metni(paket):
    return " ".join(k["metin"] for k in paket)


def paket_sesi(paket, oku):
    """`oku(yol)` → 16 kHz mono float32 dizi."""
    import numpy as np

    ara = np.zeros(int(ARA_SN * 16000), dtype=np.float32)
    parcalar = []
    for k in paket:
        parcalar += [ara, oku(k["yol"])]
    return np.concatenate(parcalar[1:]).astype(np.float32)


def artir(x, rng, olasilik=0.5):
    """`olasilik` ile telefon kanalı. Telefonların yarısı temiz G.711, yarısı zor hat. `rng`: numpy Generator."""
    from ses_kanali import telefon_kanali

    if rng.random() >= olasilik:
        return x
    tohum = int(rng.integers(2 ** 31))
    if rng.random() < 0.5:
        return telefon_kanali(x, 16000)
    return telefon_kanali(x, 16000, kodek="amr_benzeri" if rng.random() < 0.5 else "g711",
                          gurultu_snr_db=float(rng.uniform(10, 30)), paket_kaybi=float(rng.uniform(0, 0.05)), tohum=tohum)


def son_kontrol_noktasi(klasor):
    """Yarım yazılmamış en yeni checkpoint-N klasörü; yoksa None."""
    gerekli = {"trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors"}
    if not os.path.isdir(klasor):
        return None
    tam = [d for d in os.listdir(klasor) if d.startswith("checkpoint-") and d[11:].isdigit()
           and gerekli <= set(os.listdir(os.path.join(klasor, d)))]
    return os.path.join(klasor, max(tam, key=lambda d: int(d[11:]))) if tam else None
