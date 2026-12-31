"""soz_sonu_olcum testleri: yapay olasılıklar ve yapay sinyal."""

import importlib.util
import unittest

from soz_sonu_olcum import AYARLAR, enerji_sonu, oynat, ozetle, seviye_esitle, son_8_sn, soz_sonu, yuzdelik

# 1 sn konuşma, 0,5 sn duraklama, 1 sn konuşma, 2 sn sessizlik (0,1 sn'lik pencereler)
SOZ = [0.9] * 10 + [0.0] * 5 + [0.9] * 10 + [0.0] * 20


class TestSozSonu(unittest.TestCase):
    def test_bekleme_kesme_ve_gecikme(self):
        kisa = oynat(SOZ, 2.5, pencere_sn=0.1, varsayilan_sn=0.4)
        orta = oynat(SOZ, 2.5, pencere_sn=0.1)
        self.assertEqual((kisa["erken"], orta["erken"]), (1, 0))
        self.assertAlmostEqual(kisa["gecikme"], 0.4)
        self.assertAlmostEqual(orta["gecikme"], 0.7)

    def test_soz_sirasi_modeli(self):
        dogru = oynat(SOZ, 2.5, lambda sn: 0.9 if sn > 2.5 else 0.1, pencere_sn=0.1)
        self.assertEqual(dogru["erken"], 0)
        self.assertAlmostEqual(dogru["gecikme"], 0.4)
        self.assertEqual([(q, b) for _, q, b in dogru["duraklama"]], [(0.1, False), (0.9, True)])
        ters = oynat(SOZ, 2.5, lambda sn: 0.1 if sn > 2.5 else 0.9, pencere_sn=0.1)
        self.assertEqual(ters["erken"], 1)
        self.assertAlmostEqual(ters["gecikme"], 1.5)

    def test_ozet(self):
        a = oynat(SOZ, 2.5, lambda sn: 0.9, pencere_sn=0.1)
        b = oynat([0.9] * 30, 2.5, lambda sn: 0.9, pencere_sn=0.1)      # hat gürültüsü: karar hiç gelmiyor
        o = ozetle([a, b], 5.0)
        self.assertEqual((o["kesilen_kayit_%"], o["dakikada_kesme"], o["karar_yok_%"]), (50, 12, 50))
        self.assertEqual((o["tur_yanlis_bitti_%"], o["tur_kacan_bitti_%"]), (100, 0))
        self.assertIsNone(ozetle([oynat(SOZ, 2.5, pencere_sn=0.1)], 2.5)["tur_yanlis_bitti_%"])
        with self.assertRaises(ValueError):
            ozetle([], 1)

    def test_yuzdelik_ve_ayarlar(self):
        self.assertEqual((yuzdelik([3, 1, 2], 0.5), yuzdelik(range(1, 11), 0.9), yuzdelik([], 0.5)), (2, 9, None))
        for ayar in AYARLAR.values():
            oynat(SOZ, 2.5, **{k: v for k, v in ayar.items() if k != "tur"})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy yok")
    def test_ses_yardimcilari(self):
        import numpy as np
        rng = np.random.default_rng(0)
        t = np.arange(32000) / 16000
        for gurultu in (0.0, 0.003):
            x = np.concatenate([0.3 * np.sin(2 * np.pi * 200 * t), np.zeros(16000)]) + gurultu * rng.standard_normal(48000)
            self.assertAlmostEqual(enerji_sonu(x), 2.0, delta=0.03)
        # Sözden 1 sn sonraki tık son sayılmamalı; kısık kayıt seviyeye gelmeli
        x = np.concatenate([0.003 * np.sin(2 * np.pi * 200 * t), np.zeros(32000)])
        x[48000:48400] = 0.5
        p = [0.9] * 62 + [0.0] * 63
        self.assertGreater(enerji_sonu(x), 2.9)
        self.assertAlmostEqual(soz_sonu(x, p), 2.0, delta=0.03)
        self.assertIsNone(soz_sonu(x, [0.0] * 125))
        y = seviye_esitle(x, p)
        self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(y[:31000] ** 2))), -20, delta=0.1)
        self.assertLessEqual(np.abs(y).max(), 1)
        y = son_8_sn(np.ones(16000))
        self.assertEqual((len(y), y[0], y[-1]), (128000, 0, 1))
        self.assertEqual(son_8_sn(np.arange(200000))[0], 72000)


if __name__ == "__main__":
    unittest.main()
