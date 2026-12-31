"""Arayanın sözünün bittiğine karar verir. Yalnızca standart kütüphane.

Girdi herhangi bir VAD'ın pencere başına konuşma olasılığıdır (Silero VAD: 8 kHz'te 256 örnek = 32 ms).

    ks = KonusmaSonu()
    for olasilik in vad_olasiliklari:
        for olay in ks.ilerle(olasilik):
            "basladi"  -> asistan konuşuyorsa sustur
            "taslak"   -> o ana kadarki sesi STT'ye gönder; varsa ks.bitti_olasiligi(p) çağır
            "iptal"    -> arayan sürdürdü, taslak sonucunu kullanma
            "bitti"    -> son taslağın metnini dil modeline ver

STT, söz bitti mi diye beklenirken çalışır; bekleme ile STT süresi üst üste biner, toplanmaz.
"""


class KonusmaSonu:
    def __init__(self, pencere_sn=0.032, esik=0.5, alt_esik=0.35, en_az_konusma=0.1,
                 taslak_sn=0.2, hizli_sn=0.4, varsayilan_sn=0.7, sabirli_sn=1.5, azami_sn=28.0):
        if not taslak_sn <= hizli_sn <= varsayilan_sn <= sabirli_sn:
            raise ValueError("taslak ≤ hizli ≤ varsayilan ≤ sabirli olmalı")
        self.pencere_sn, self.esik, self.alt_esik = pencere_sn, esik, alt_esik
        self.en_az_konusma, self.taslak_sn = en_az_konusma, taslak_sn
        self.hizli_sn, self.varsayilan_sn, self.sabirli_sn = hizli_sn, varsayilan_sn, sabirli_sn
        self.azami_sn = azami_sn          # Whisper 30 sn'lik pencereyle çalışır
        self.sabirli = False              # numara, adres, IBAN sorulduktan sonra True yap
        self._sifirla()

    def _sifirla(self):
        self.konusuyor, self._taslak_var = False, False
        self._sesli = self._sessiz = self._toplam = 0
        self._bekle = None

    def bitti_olasiligi(self, p, esik=0.5):
        """Söz sırası modelinin (ör. Smart Turn) son taslak için sonucu. "iptal" sonrası gelen sonucu verme."""
        if self._taslak_var:
            self._bekle = self.hizli_sn if p >= esik else self.sabirli_sn

    def _bekleme(self):
        if self.sabirli:
            return self.sabirli_sn
        return self.varsayilan_sn if self._bekle is None else self._bekle

    def ilerle(self, olasilik):
        n = lambda sn: max(1, round(sn / self.pencere_sn))
        if not self.konusuyor:
            self._sesli = self._sesli + 1 if olasilik >= self.esik else 0
            if self._sesli < n(self.en_az_konusma):
                return []
            self.konusuyor, self._toplam = True, self._sesli
            return ["basladi"]

        olaylar = []
        self._toplam += 1
        # İki eşik arasında kalan pencere durumu değiştirmez: sessizlik sayacı sürüyorsa sürer
        if olasilik >= self.esik:
            self._sessiz, self._bekle = 0, None
            if self._taslak_var:
                self._taslak_var = False
                olaylar.append("iptal")
        elif olasilik < self.alt_esik or self._sessiz:
            self._sessiz += 1

        if self._sessiz >= n(self.taslak_sn) and not self._taslak_var:
            self._taslak_var = True
            olaylar.append("taslak")
        if self._taslak_var and self._sessiz >= n(self._bekleme()):
            self._sifirla()
            olaylar.append("bitti")
        elif self._toplam >= n(self.azami_sn):
            if not self._taslak_var:
                olaylar.append("taslak")
            self._sifirla()
            olaylar.append("bitti")
        return olaylar


def metin_hazir_sn(bekleme_sn, stt_sn, taslak_sn=0.2):
    """Arayan sustuktan sonra kesin metnin hazır olduğu an (taslak STT ile)."""
    return max(bekleme_sn, taslak_sn + stt_sn)
