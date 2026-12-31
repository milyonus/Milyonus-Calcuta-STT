"""Söz sonu kararını kayıt üzerinde ölçer: kaç söz yarıda kesiliyor, karar ne kadar gecikiyor?

VAD olasılıkları bir kez hesaplanır, bekleme ayarları aynı olasılıklarla tekrar oynatılır. Yalnızca standart kütüphane
(ses işlevleri numpy ister).
"""

import math

from konusma_sonu import KonusmaSonu

# Ad → KonusmaSonu ayarı. "tur": söz sırası modeli (Smart Turn) kullanılsın mı
AYARLAR = {
    "0,4 sn": {"varsayilan_sn": 0.4},
    "0,7 sn": {},
    "1,5 sn": {"varsayilan_sn": 1.5},
    "Smart Turn 0,4 / 1,5": {"tur": True},
}


def oynat(olasiliklar, son_sn, tur=None, pencere_sn=0.032, **ayar):
    """Bir kaydı canlıymış gibi işler. son_sn: konuşmanın gerçekten bittiği an. tur(sn): o ana kadarki ses için "bitti" olasılığı.

    erken = söz sürerken verilen "bitti" sayısı; gecikme = gerçek sondan karara geçen süre (karar verilmediyse None);
    duraklama = [(taslak anı, tur olasılığı, konuşma gerçekten bitmiş mi)].
    """
    ks = KonusmaSonu(pencere_sn=pencere_sn, **ayar)
    erken, gecikme, duraklama = 0, None, []
    for i, p in enumerate(olasiliklar, 1):
        sn = i * pencere_sn
        for olay in ks.ilerle(p):
            if olay == "taslak" and tur is not None:
                q = tur(sn)
                duraklama.append((sn, q, sn >= son_sn))
                ks.bitti_olasiligi(q)
            elif olay == "bitti":
                if sn < son_sn:
                    erken += 1
                elif gecikme is None:
                    gecikme = sn - son_sn
    return {"erken": erken, "gecikme": gecikme, "duraklama": duraklama}


def yuzdelik(x, q):
    """En yakın sıra yöntemi; boşsa None."""
    x = sorted(x)
    return x[max(0, math.ceil(q * len(x)) - 1)] if x else None


def ozetle(sonuclar, konusma_sn):
    """oynat() çıktılarından tek satır. konusma_sn: kayıtların toplam konuşma süresi."""
    if not sonuclar:
        raise ValueError("özetlenecek kayıt yok")
    n, g = len(sonuclar), [s["gecikme"] for s in sonuclar if s["gecikme"] is not None]
    ara = [q for s in sonuclar for _, q, bitmis in s["duraklama"] if not bitmis]
    son = [q for s in sonuclar for _, q, bitmis in s["duraklama"] if bitmis]
    oran = lambda x, kosul: 100 * sum(map(kosul, x)) / len(x) if x else None
    return {"kayit": n, "kesilen_kayit_%": 100 * sum(s["erken"] > 0 for s in sonuclar) / n,
            "dakikada_kesme": 60 * sum(s["erken"] for s in sonuclar) / konusma_sn,
            "karar_p50_sn": yuzdelik(g, 0.5), "karar_p90_sn": yuzdelik(g, 0.9),
            "karar_yok_%": 100 * (n - len(g)) / n,
            "tur_yanlis_bitti_%": oran(ara, lambda q: q >= 0.5), "tur_kacan_bitti_%": oran(son, lambda q: q < 0.5)}


def seviye_esitle(x, olasilik, hedef_db=-20, pencere=512):
    """Konuşma bölümlerinin RMS'ini hedef_db'ye getirir (FLEURS'te kayıtlar arası fark 40 dB'yi buluyor). Konuşma yoksa olduğu gibi."""
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    var = np.repeat(np.asarray(olasilik) >= 0.5, pencere)[:len(x)]
    if not var.any():
        return x
    rms = np.sqrt(np.mean(x[:len(var)][var].astype(np.float64) ** 2)) + 1e-12
    return np.clip(x * (10 ** (hedef_db / 20) / rms), -1, 1).astype(np.float32)


def soz_sonu(x, olasilik, sr=16000, pay_sn=0.3, pencere=512):
    """Konuşmanın bittiği an (sn). Temiz, geniş bant sesteki VAD kabaca sınırlar, enerji ince ayarlar.

    Yalnız enerji yetmez: FLEURS kayıtlarının yarısında sözden saniyeler sonra tık veya nefes var.
    """
    import numpy as np

    k = np.nonzero(np.asarray(olasilik) >= 0.5)[0]
    if not len(k):
        return None
    return enerji_sonu(x[:int((k[-1] + 1) * pencere + pay_sn * sr)], sr)


def enerji_sonu(x, sr=16000, dusus_db=35):
    """Temiz sesteki tepeden en çok dusus_db düşük son 20 ms'lik çerçevenin bitişi (sn)."""
    import numpy as np

    n = sr // 50
    c = np.asarray(x, dtype=np.float64)[:len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10((c ** 2).mean(axis=1) + 1e-12)
    esik = max(db.max() - dusus_db, np.quantile(db, 0.05) + 10)   # sürekli arka plan gürültüsü konuşma sayılmasın
    esik = min(esik, db.max() - 10)
    return float((np.nonzero(db >= esik)[0][-1] + 1) * n / sr)


def son_8_sn(x, sr=16000):
    """Smart Turn girdisi: son 8 sn; kısaysa başı sıfırla doldurulur, konuşma sonda kalır."""
    import numpy as np

    x = np.asarray(x, dtype=np.float32)[-8 * sr:]
    return np.pad(x, (8 * sr - len(x), 0))
