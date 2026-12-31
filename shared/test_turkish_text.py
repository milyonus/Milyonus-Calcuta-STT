"""
turkish_text testleri. Çalıştırma (proje kökünden veya bu klasörden):

    python3 -m unittest discover -s shared -v
"""

import csv
import json
import os
import unittest

import turkish_text
from turkish_text import (FREYA_CHARS, attach_suffix, expand_for_tts, fit_charset,
                          normalize_for_wer, number_to_words, ordinal_to_words, tr_lower)

HERE = os.path.dirname(os.path.abspath(__file__))
ZOR_TEST = os.path.join(HERE, "eval_sets", "tr_zor_test.tsv")


class TestTrLower(unittest.TestCase):
    def test_dotted_and_dotless_i(self):
        self.assertEqual(tr_lower("IŞIK İSTANBUL"), "ışık istanbul")
        # str.lower() bunu yanlış yapar:
        self.assertNotEqual("IŞIK".lower(), "ışık")


class TestNumbers(unittest.TestCase):
    def test_cardinals(self):
        cases = {
            0: "sıfır", 1: "bir", 10: "on", 11: "on bir", 100: "yüz", 101: "yüz bir",
            999: "dokuz yüz doksan dokuz", 1000: "bin", 1001: "bin bir", 1990: "bin dokuz yüz doksan",
            2026: "iki bin yirmi altı", 21000: "yirmi bir bin", 1_000_000: "bir milyon",
            1_250_000: "bir milyon iki yüz elli bin", 2_000_000_000: "iki milyar", -5: "eksi beş",
        }
        for n, expected in cases.items():
            with self.subTest(n=n):
                self.assertEqual(number_to_words(n), expected)

    def test_ordinals(self):
        cases = {1: "birinci", 3: "üçüncü", 4: "dördüncü", 6: "altıncı", 9: "dokuzuncu",
                 21: "yirmi birinci", 90: "doksanıncı", 100: "yüzüncü", 1000: "bininci"}
        for n, expected in cases.items():
            with self.subTest(n=n):
                self.assertEqual(ordinal_to_words(n), expected)


class TestAttachSuffix(unittest.TestCase):
    def test_cases(self):
        cases = [
            ("üç", "te", "üçte"),                    # sert ünsüz -> t
            ("dört", "e", "dörde"),                  # yumuşama
            ("dört", "üncü", "dördüncü"),
            ("altı", "ya", "altıya"),
            ("altı", "ıncı", "altıncı"),             # ünlüyle biten sayıda ünlü düşer
            ("lira", "ye", "liraya"),                # TL'ye -> liraya (yeniden uyum)
            ("dolar", "ye", "dolara"),               # USD'ye -> dolara (y düşer)
            ("dolar", "nin", "doların"),             # USD'nin -> doların (n düşer)
            ("dolar", "sı", "doları"),               # iyelik s düşer
            ("beş", "se", "beşse"),                  # şart eki: s düşmez
            ("megabayt", "ı", "megabaytı"),
            ("yedi", "in", "yedinin"),
            ("iki bin yirmi üç", "teki", "iki bin yirmi üçteki"),  # -ki değişmez
            ("dolar", "daki", "dolardaki"),
            ("doksan", "larda", "doksanlarda"),
            ("on iki", "de", "on ikide"),
            ("otuz", "da", "otuzda"),
            ("kırk", "ı", "kırkı"),
        ]
        for phrase, suffix, expected in cases:
            with self.subTest(phrase=phrase, suffix=suffix):
                self.assertEqual(attach_suffix(phrase, suffix), expected)

    def test_no_suffix(self):
        self.assertEqual(attach_suffix("yüz", None), "yüz")


class TestZorTestSeti(unittest.TestCase):
    """eval_sets/tr_zor_test.tsv içindeki her satır bir regresyon testidir."""

    def test_expected_readings(self):
        with open(ZOR_TEST, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertGreater(len(rows), 40)
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertEqual(expand_for_tts(row["metin"]), row["beklenen_okunus"])


class TestCagriIcerigi(unittest.TestCase):
    """Telefon, IBAN, kod, plaka, adres: yazım çeşitleri ve dokunulmaması gerekenler."""

    def esit(self, cases):
        for metin, beklenen in cases.items():
            with self.subTest(metin=metin):
                self.assertEqual(expand_for_tts(metin), beklenen)

    def test_telefon_yazimlari_ayni_okunur(self):
        okunus = "sıfır beş yüz yetmiş, yüz yirmi üç, kırk beş, altmış yedi"
        self.esit({m: okunus for m in ("0570 123 45 67", "05701234567", "0 570 123 45 67",
                                      "(0570) 123 45 67", "0(570)123 45 67", "0570-123-45-67")})
        self.esit({"+905701234567": "artı doksan, " + okunus.removeprefix("sıfır ")})

    def test_dokunulmayanlar(self):
        self.esit({
            "50 TL 25 kuruş": "elli lira yirmi beş kuruş",       # plaka değil
            "12 TL 500 gram": "on iki lira beş yüz gram",
            "20 GB 1000 dakika": "yirmi gigabayt bin dakika",
            "1.250.000 lira": "bir milyon iki yüz elli bin lira",
            "Oran 0,05 oldu.": "Oran sıfır virgül sıfır beş oldu.",
            "Kod 100 TL indirim sağlıyor.": "Kod yüz lira indirim sağlıyor.",
            "Posta kodu 34710, alan kodu 212.": "Posta kodu otuz dört bin yedi yüz on, alan kodu iki yüz on iki.",
            "Kapı numarası 1453.": "Kapı numarası bin dört yüz elli üç.",
            "No, istemiyorum.": "No, istemiyorum.",
            "Dün geldi.Sonra gitti.": "Dün geldi.Sonra gitti.",
        })

    def test_yaziyla_biten_tutar_ve_birim(self):
        self.esit({
            "yüz elli TL'yi": "yüz elli lirayı",
            "iki buçuk milyon tl": "iki buçuk milyon lira",
            "3 bin ₺ ödedim": "üç bin lira ödedim",
            "$15 bin": "on beş bin dolar",
            "€2,5 milyon": "iki virgül beş milyon avro",
            "200 bin km": "iki yüz bin kilometre",
            "TL50": "elli lira",
            "TL hesabı": "te le hesabı",                        # tutar yoksa harf harf
        })

    def test_eksi(self):
        self.esit({"\u22125 °C": "eksi beş derece", "-15 bin TL": "eksi on beş bin lira", "-$20": "eksi yirmi dolar",
                   "-%5": "eksi yüzde beş", "%-5": "eksi yüzde beş", "-5%": "eksi yüzde beş",
                   "5-10°C": "beş on derece", "10-20 TL": "on yirmi lira"})   # aralık eksi değildir

    def test_buyuk_harften_once_sira_sayisi(self):
        self.esit({
            "2. Abdülhamit dönemi": "ikinci Abdülhamit dönemi",
            "3. Kat'ta": "üçüncü Kat'ta",
            "3. İcra Dairesi": "üçüncü İcra Dairesi",
            "Kalan ürün 7. Sonra döndük.": "Kalan ürün yedi. Sonra döndük.",   # cümle sonu
            "3. Katılım arttı.": "üç. Katılım arttı.",
            "No: 5. Kat 3": "numara beş. Kat üç",
        })

    def test_noktali_ondalik_ve_saat(self):
        self.esit({
            "2.5 milyon TL": "iki virgül beş milyon lira", "12.50 TL": "on iki lira elli kuruş",
            "%3.5": "yüzde üç virgül beş", "3.5 puan": "üç virgül beş puan",
            "1.250 TL": "bin iki yüz elli lira", "1.250.000 TL": "bir milyon iki yüz elli bin lira",   # binlik nokta
            "Toplantı 14.30.": "Toplantı on dört otuz.", "09.00-18.00": "dokuzdan on sekize kadar",
            "09:00-18:00'e kadar": "dokuzdan on sekize kadar", "09:00-18:00'dir": "dokuzdan on sekize kadardır",
            "05.10-10.10": "beş on-on on",                      # saat mi gün.ay mı belli değil
        })

    def test_kisa_kodlar(self):
        self.esit({"MP3 ve 5G": "em pi üç ve beş ge", "4.5G": "dört buçuk ge", "A101'den": "a yüz birden",
                   "20 GB": "yirmi gigabayt", "5 dk/gün": "beş dakika/gün"})
        self.assertEqual(normalize_for_wer("MP3 ve 5G"), "mp3 ve 5g")   # WER'de yazım korunur

    def test_ust_simge_cokertmez(self):
        self.assertEqual(expand_for_tts("x@².com"), "iks et ² nokta kom")

    def test_kod_rakam_ayari(self):
        eski = turkish_text.CODE_DIGIT_MODE
        try:
            turkish_text.CODE_DIGIT_MODE = "tek"
            self.assertEqual(expand_for_tts("AB1204"), "a be, bir iki sıfır dört")
        finally:
            turkish_text.CODE_DIGIT_MODE = eski

    def test_net_adresi_parcalari(self):
        self.esit({
            "https://example.com/iade-formu": "example nokta kom bölü iade tire formu",
            "bilgi@ptt.example.net": "bilgi et pe te te nokta example nokta net",
            "INFO@example.com": "info et example nokta kom",
        })


class TestFitCharset(unittest.TestCase):
    def test_sozluk_kaynakla_ayni(self):
        with open(os.path.join(HERE, "eval_sets", "freya_char_vocab.json"), encoding="utf-8") as f:
            self.assertEqual(FREYA_CHARS, {c for c in json.load(f) if len(c) == 1})

    def test_eslemeler(self):
        cases = {
            "Harika, bu iyi!": "Harika, bu iyi.", "Ne?!": "Ne?", "Dur!!!": "Dur.",
            "Millî (ulusal) “takım”": "Milli, ulusal, takım", "Dinî bayram…": "Dini bayram...",
            "Kâr ve hâlâ": "Kâr ve hâlâ", "Yağmur Ğ": "Yağmur ğ",
        }
        for metin, beklenen in cases.items():
            with self.subTest(metin=metin):
                self.assertEqual(fit_charset(metin), beklenen)

    def test_butun_metinler_sozluge_sigar(self):
        yollar = (ZOR_TEST, os.path.join(HERE, "..", "data_collection", "cagri_test_seti_v0", "senaryolar.tsv"))
        for yol in filter(os.path.exists, yollar):  # senaryolar.tsv açık pakette yok
            with open(yol, encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    with self.subTest(id=row["id"]):
                        acik = expand_for_tts(row["metin"])
                        self.assertFalse(set(fit_charset(acik)) - FREYA_CHARS)
                        self.assertNotRegex(acik, r"\d")  # okunmamış rakam kalmadı


class TestNormalizeForWer(unittest.TestCase):
    def test_equivalences(self):
        pairs = [
            ("Toplantı 14:30'da!", "toplantı on dört otuzda"),
            ("Kâr %15 arttı.", "kar yüzde on beş arttı"),
            ("İSTANBUL'da IŞIK var.", "istanbulda ışık var"),
            ("Ekip 2023'te kuruldu.", "ekip iki bin yirmi üçte kuruldu"),
            ("Fiyat 100 TL'ye çıktı.", "fiyat yüz liraya çıktı"),
            ("15 bin TL", "on beş bin lira"),
            ("15 bin TL", "15000 TL"),
            ("Saat 14.30'da", "saat 14:30'da"),
            ("KDV dahil.", "kdv dahil"),
            ("0570 123 45 67", "sıfır beş yüz yetmiş yüz yirmi üç kırk beş altmış yedi"),
            ("05701234567", "0570 123 45 67"),
            ("TR009999901234567890123456", "TR00 9999 9012 3456 7890 1234 56"),
            ("Kodum AB1234.", "kodum a be on iki otuz dört"),
            ("Yakamoz Sk. No: 5", "yakamoz sokak numara beş"),
            ("Son 4 hanesi 4821", "son dört hanesi dört sekiz iki bir"),
            ("a.b@example.com", "a nokta be et example nokta kom"),
        ]
        for written, spoken in pairs:
            with self.subTest(written=written):
                self.assertEqual(normalize_for_wer(written), normalize_for_wer(spoken))

    def test_output_shape(self):
        self.assertEqual(normalize_for_wer("  Merhaba,   DÜNYA!  "), "merhaba dünya")


class TestNoktaliSaat(unittest.TestCase):
    def test_saat_sozcugunden_sonra(self):
        self.assertEqual(expand_for_tts("saat 14.30"), expand_for_tts("saat 14:30"))
        self.assertEqual(expand_for_tts("Saat 9.15'te gelin."), expand_for_tts("Saat 9:15'te gelin."))
        self.assertIn("otuz.", expand_for_tts("Randevu saat 14.30."))


if __name__ == "__main__":
    unittest.main()
