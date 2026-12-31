"""Whisper pipeline'ı ile yazıya dökme; 30 saniyeden uzun kayıtlar da çalışır.

Whisper tek seferde 30 sn işler. Daha uzun kayıt, kısalarla aynı batch'e girince pipeline çöker
(FLEURS Türkçe testinde 36,8 sn'lik kayıt var); tek başına da zaman damgası ister.
"""
SINIR = 30 * 16000   # örnek, 16 kHz
GK = {"language": "turkish", "task": "transcribe"}   # Aşama 1 ölçümlerinin ayarı; eski sayılarla kıyas için değişmez
# Canlı hat. Whisper kod ve IBAN'da bazen aynı parçayı 444 belirtece kadar tekrarlar ("A-A-A…"): sonuç çöp olur
# ve iş ~5 sn sürüp kuyruğu tıkar. Aynı 12 belirtecin ikinci kez yazılması yasaklanınca döngü kırılır.
GK_CANLI = {**GK, "no_repeat_ngram_size": 12}


def yaziya_dok(asr, diziler, batch=8, gk=GK):
    """16 kHz dizileri verilen sırayla metne çevirir. Uzunlar önce ve tek tek: sorun varsa hemen görünür."""
    metin = [None] * len(diziler)

    def girdi(i):
        return {"raw": diziler[i].copy(), "sampling_rate": 16000}   # pipeline sözlüğü boşaltır; dizi korunur

    kisa = []
    for i, d in enumerate(diziler):
        if len(d) > SINIR:
            metin[i] = asr(girdi(i), return_timestamps=True, generate_kwargs=dict(gk))["text"].strip()
        else:
            kisa.append(i)
    if kisa:
        for i, c in zip(kisa, asr([girdi(i) for i in kisa], batch_size=batch, generate_kwargs=dict(gk)), strict=True):
            metin[i] = c["text"].strip()
    return metin
