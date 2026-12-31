"""Telefon kanalı simülasyonu: STT ölçümü ve eğitimde veri artırma için.

Yalnızca numpy gerekir; import fonksiyonların içindedir, böylece modül numpy olmadan da yüklenir.

    from ses_kanali import telefon_kanali
    y = telefon_kanali(x)                                    # 300-3400 Hz + G.711 mu-law
    y = telefon_kanali(x, gurultu_snr_db=15, paket_kaybi=0.03, kodek="amr_benzeri", tohum=0)

Gerçek bir telefon görüşmesinin yerini tutmaz (yankı, jitter, gerçek kodek yok).
"""

TELEFON_SR = 8000
BANT = (300.0, 3400.0)
KODEKLER = ("g711", "amr_benzeri", None)
_CERCEVE = 160  # 8 kHz'te 20 ms


def yeniden_ornekle(dizi, sr_giris, sr_cikis, bant=None):
    """Bant sınırlı (FFT) yeniden örnekleme; istenirse aynı adımda bant geçiren süzgeç (faz kaydırmaz)."""
    import math
    import numpy as np

    x = np.asarray(dizi, dtype=np.float64)
    if len(x) == 0:
        return x
    g = math.gcd(sr_giris, sr_cikis)
    asagi, yukari = sr_giris // g, sr_cikis // g
    # Sona 0,1 sn sessizlik: FFT'nin dairesel taşması sinyalin başına binmesin
    blok = math.ceil((len(x) + sr_giris // 10) / asagi)
    n_giris, n_cikis = blok * asagi, blok * yukari
    X = np.fft.rfft(x, n_giris)
    f = np.fft.rfftfreq(n_giris, 1 / sr_giris)
    if bant:
        alt, ust = bant
        with np.errstate(divide="ignore"):
            X *= 1 / np.sqrt(1 + (alt / f) ** 8) / np.sqrt(1 + (f / ust) ** 16)
    # Düşük Nyquist'in üstü aşağıda kesilir (katlanma olmaz); son %7'de yumuşak iniş çınlamayı azaltır
    nyq = min(sr_giris, sr_cikis) / 2
    if sr_giris != sr_cikis:
        X *= 0.5 * (1 + np.cos(np.pi * np.clip((f / nyq - 0.93) / 0.07, 0, 1)))
    k = n_cikis // 2 + 1
    Y = np.zeros(k, dtype=complex)
    m = min(k, len(X))
    Y[:m] = X[:m]
    y = np.fft.irfft(Y, n_cikis) * (n_cikis / n_giris)
    return y[:math.ceil(len(x) * yukari / asagi)]


def g711_mu_law(x):
    """G.711 mu-law kodla + çöz. Giriş/çıkış [-1, 1]; 8 bitlik gerçek parçalı nicemleme."""
    import numpy as np

    pcm = np.rint(np.clip(x, -1.0, 1.0) * 32767).astype(np.int64)
    # 14 bitlik genlik (ITU-T G.711), 33 sapma payı
    b = np.minimum(np.abs(pcm) // 4, 8158) + 33
    parca = np.floor(np.log2(b)).astype(np.int64) - 5          # 0..7
    basamak = (b >> (parca + 1)) & 15
    deger = ((2 * basamak + 33) << parca) - 33
    return np.where(pcm < 0, -deger, deger) * 4 / 32768.0


def _pembe_gurultu(n, rng):
    import numpy as np

    X = np.fft.rfft(rng.standard_normal(n))
    X /= np.sqrt(np.maximum(np.arange(len(X)), 1))
    X[0] = 0
    y = np.fft.irfft(X, n)
    return y / max(np.sqrt(np.mean(y ** 2)), 1e-12)


def _amr_benzeri(x, adim):
    """Düşük bit hızlı konuşma kodeği İZLENİMİ; gerçek AMR-NB değil.

    20 ms'lik pencerelerde spektrumu, yerel zarfın belli bir oranındaki adımlarla kabaca nicemler:
    zayıf bileşenler silinir, hata konuşmanın zarfını izler.
    """
    import numpy as np

    n, H = len(x), _CERCEVE // 2
    cerceve_sayisi = n // H + 2
    dolgulu = np.zeros((cerceve_sayisi + 1) * H)
    dolgulu[H:H + n] = x
    pencere = np.sin(np.pi * (np.arange(_CERCEVE) + 0.5) / _CERCEVE)  # analiz*sentez toplamı = 1
    S = np.fft.rfft(dolgulu[np.arange(cerceve_sayisi)[:, None] * H + np.arange(_CERCEVE)] * pencere, axis=1)
    guc = np.pad(np.abs(S) ** 2, ((0, 0), (4, 4)), mode="edge")
    zarf = np.sqrt(sum(guc[:, i:i + S.shape[1]] for i in range(9)) / 9) + 1e-9
    q = zarf * adim
    S = (np.rint(S.real / q) + 1j * np.rint(S.imag / q)) * q
    cerceveler = np.fft.irfft(S, _CERCEVE, axis=1) * pencere
    y = np.zeros_like(dolgulu)
    for i, c in enumerate(cerceveler):
        y[i * H:i * H + _CERCEVE] += c
    return y[H:H + n]


def _paket_kaybi(x, oran, ort_kesinti, rng):
    """20 ms'lik paketler öbek öbek kaybolur; boşluk, son paketin sönen tekrarıyla doldurulur."""
    import numpy as np

    y = x.copy()
    cikis = 1.0 / ort_kesinti                       # kayıptan çıkma olasılığı
    giris = min(1.0, oran * cikis / (1.0 - oran))   # uzun vadede kayıp payı = oran
    kayip = rng.random() < oran
    son, ust_uste = np.zeros(_CERCEVE), 0
    for b in range(0, len(x), _CERCEVE):
        if kayip:
            ust_uste += 1
            y[b:b + _CERCEVE] = son[:len(y) - b] * max(0.0, 1.0 - 0.25 * ust_uste)
        else:
            ust_uste = 0
            son = np.zeros(_CERCEVE)
            son[:len(x[b:b + _CERCEVE])] = x[b:b + _CERCEVE]
        kayip = rng.random() < ((1 - cikis) if kayip else giris)
    return y


def telefon_kanali(dizi, sr=16000, *, kodek="g711", gurultu_snr_db=None, paket_kaybi=0.0,
                   ort_kesinti=2.0, amr_adim=0.8, tohum=None):
    """Mono sesi telefon hattından geçmiş gibi işler. Çıktı: aynı sr ve uzunlukta float32, [-1, 1].

    kodek:          "g711" (varsayılan), "amr_benzeri" (kaba kayıplı sıkıştırma) veya None
    gurultu_snr_db: kodekten önce eklenen pembe gürültü; None = gürültüsüz
    paket_kaybi:    kaybolan 20 ms'lik paketlerin oranı, 0 ile 0.5 arası
    ort_kesinti:    bir kesintinin ortalama paket sayısı
    amr_adim:       büyüdükçe "amr_benzeri" bozulması artar
    tohum:          gürültü ve kayıp için; aynı tohum aynı çıktıyı verir
    """
    import numpy as np

    x = np.asarray(dizi)
    if x.ndim != 1:
        raise ValueError("telefon_kanali mono (tek boyutlu) dizi bekler")
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError("telefon_kanali [-1, 1] aralığında float dizi bekler (int16 ise 32768'e böl)")
    if kodek not in KODEKLER:
        raise ValueError(f"kodek şunlardan biri olmalı: {KODEKLER}")
    if not 0 <= paket_kaybi <= 0.5:
        raise ValueError("paket_kaybi 0 ile 0.5 arasında olmalı")
    if ort_kesinti < 1:
        raise ValueError("ort_kesinti en az 1 olmalı")
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng(tohum)
    y = yeniden_ornekle(x, sr, TELEFON_SR, bant=BANT)
    if gurultu_snr_db is not None:
        rms = np.sqrt(np.mean(y ** 2))
        y = y + _pembe_gurultu(len(y), rng) * rms * 10 ** (-gurultu_snr_db / 20)
    y = np.clip(y, -1.0, 1.0)
    if kodek == "g711":
        y = g711_mu_law(y)
    elif kodek == "amr_benzeri":
        y = _amr_benzeri(y, amr_adim)
    if paket_kaybi:
        y = _paket_kaybi(y, paket_kaybi, ort_kesinti, rng)
    y = yeniden_ornekle(y, TELEFON_SR, sr)[:len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def bant_gucu_db(dizi, sr, alt, ust):
    """[alt, ust) Hz aralığındaki toplam güç (dB, göreli)."""
    import numpy as np

    x = np.asarray(dizi, dtype=np.float64)
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(10 * np.log10(P[(f >= alt) & (f < ust)].sum() / len(x) + 1e-20))


def oz_test(sr=16000):
    """Colab'da da çalışan öz-test: uzunluk, değer aralığı, bant genişliği, gürültü, kayıp. Hata varsa durur."""
    import numpy as np

    rng = np.random.default_rng(0)
    beyaz = (0.1 * rng.standard_normal(3 * sr + 7)).astype(np.float32)
    for kodek in KODEKLER:
        y = telefon_kanali(beyaz, sr, kodek=kodek, gurultu_snr_db=20, paket_kaybi=0.05, tohum=1)
        assert len(y) == len(beyaz) and y.dtype == np.float32, f"{kodek}: uzunluk/tip bozuk"
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0, f"{kodek}: değer aralığı bozuk"

    y = telefon_kanali(beyaz, sr)
    fark = {ad: bant_gucu_db(y, sr, a, u) - bant_gucu_db(beyaz, sr, a, u)
            for ad, a, u in [("0-150 Hz", 0, 150), ("500-3000 Hz", 500, 3000), ("4200 Hz üstü", 4200, sr / 2)]}
    for ad, db in fark.items():
        print(f"  {ad:13} {db:7.1f} dB")
    assert abs(fark["500-3000 Hz"]) < 1, "konuşma bandı korunmuyor"
    assert fark["0-150 Hz"] < -15, "alçak frekanslar geçiyor"
    assert fark["4200 Hz üstü"] < -40, "4 kHz üstünde içerik var"
    print("ses_kanali öz-testi geçti")
    return fark
