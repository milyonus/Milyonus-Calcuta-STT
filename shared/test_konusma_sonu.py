"""konusma_sonu testleri: yapay VAD olasılıklarıyla (0,1 sn'lik pencereler)."""

import unittest

from konusma_sonu import KonusmaSonu, metin_hazir_sn


def yurut(dizi, tur=None, sabirli=False, **kw):
    """dizi: [(olasılık, sn), ...] -> [(sn, olay), ...]. tur: her taslakta verilecek söz sırası olasılığı."""
    ks = KonusmaSonu(pencere_sn=0.1, **kw)
    ks.sabirli = sabirli
    cikti, i = [], 0
    for p, sn in dizi:
        for _ in range(round(sn * 10)):
            i += 1
            for o in ks.ilerle(p):
                cikti.append((i / 10, o))
                if o == "taslak" and tur is not None:
                    ks.bitti_olasiligi(tur)
    return cikti


class TestKonusmaSonu(unittest.TestCase):
    def test_bekleme_sureleri(self):
        for tur, sabirli, bekle in ((None, False, 0.7), (0.9, False, 0.4), (0.1, False, 1.5), (0.9, True, 1.5)):
            self.assertEqual(yurut([(0.9, 1), (0, 3)], tur, sabirli),
                             [(0.1, "basladi"), (1.2, "taslak"), (round(1 + bekle, 1), "bitti")])

    def test_duraklama_taslagi_iptal_eder(self):
        self.assertEqual([o for _, o in yurut([(0.9, 1), (0, 0.5), (0.9, 1), (0, 1)])],
                         ["basladi", "taslak", "iptal", "taslak", "bitti"])
        # Taslaktan önce biten duraklama hiçbir olay üretmez
        self.assertEqual([o for _, o in yurut([(0.9, 1), (0, 0.1), (0.9, 1)])], ["basladi"])

    def test_onceki_tur_sonucu_yeni_duraklamaya_tasinmaz(self):
        ks = KonusmaSonu(pencere_sn=0.1)
        for p in [0.9] * 5 + [0] * 2:
            ks.ilerle(p)
        ks.bitti_olasiligi(0.9)
        ks.ilerle(0.9)
        ks.bitti_olasiligi(0.9)                 # geç geldi, taslak iptal oldu: yok sayılır
        self.assertEqual([ks.ilerle(0) for _ in range(7)], [[], ["taslak"], [], [], [], [], ["bitti"]])

    def test_numara_okurken_sabirli(self):
        # "sıfır beş yüz yetmiş … dört yüz on iki": gruplar arası 0,9 sn
        numara = [(0.9, 1), (0, 0.9), (0.9, 1), (0, 2)]
        self.assertEqual([o for _, o in yurut(numara)].count("bitti"), 2)
        self.assertEqual([o for _, o in yurut(numara, sabirli=True)].count("bitti"), 1)

    def test_ara_olasilik_ve_kisa_gurultu(self):
        self.assertEqual(yurut([(0.4, 2)]), [])
        self.assertEqual([o for _, o in yurut([(0.9, 1), (0.4, 2)])], ["basladi"])
        self.assertEqual(yurut([(0.9, 0.1), (0, 1)], en_az_konusma=0.2), [])

    def test_uzun_konusma_kesilir_ve_devam_eder(self):
        olay = yurut([(0.9, 60)])
        self.assertEqual([o for _, o in olay], ["basladi", "taslak", "bitti"] * 2 + ["basladi"])
        self.assertEqual(olay[2][0], 28.0)

    def test_gecersiz_sureler(self):
        with self.assertRaises(ValueError):
            KonusmaSonu(hizli_sn=1.0)

    def test_metin_hazir(self):
        self.assertEqual(metin_hazir_sn(0.7, 0.3), 0.7)
        self.assertAlmostEqual(metin_hazir_sn(0.4, 0.4), 0.6)


if __name__ == "__main__":
    unittest.main()
