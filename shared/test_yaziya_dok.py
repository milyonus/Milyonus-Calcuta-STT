import unittest
from array import array

from yaziya_dok import GK, GK_CANLI, SINIR, yaziya_dok


class Dizi(array):
    def copy(self):
        return Dizi("b", self)


def dizi(n):
    return Dizi("b", bytes(n))


class TestYaziyaDok(unittest.TestCase):
    def setUp(self):
        self.cagri = []

    def asr(self, girdi, return_timestamps=None, batch_size=1, generate_kwargs=None):
        toplu = isinstance(girdi, list)
        self.gk = generate_kwargs
        boylar = [len(g["raw"]) for g in (girdi if toplu else [girdi])]
        self.cagri.append((boylar, return_timestamps, batch_size))
        if max(boylar) > SINIR and (toplu or not return_timestamps):
            raise RuntimeError("pipeline'ın gerçek davranışı")
        c = [{"text": f" {n} "} for n in boylar]
        return c if toplu else c[0]

    def test_sira_korunur_uzunlar_tek(self):
        self.assertEqual(yaziya_dok(self.asr, [dizi(5), dizi(SINIR + 1), dizi(SINIR), dizi(7)], batch=4),
                         ["5", str(SINIR + 1), str(SINIR), "7"])
        self.assertEqual(self.cagri, [([SINIR + 1], True, 1), ([5, SINIR, 7], None, 4)])

    def test_canli_ayar_dongu_korumali(self):
        for n in (5, SINIR + 1):
            yaziya_dok(self.asr, [dizi(n)])
            self.assertEqual(self.gk, GK)
            yaziya_dok(self.asr, [dizi(n)], gk=GK_CANLI)
            self.assertEqual(self.gk, {**GK, "no_repeat_ngram_size": 12})

    def test_yalniz_uzun_ve_bos(self):
        self.assertEqual(yaziya_dok(self.asr, [dizi(SINIR + 2)]), [str(SINIR + 2)])
        self.assertEqual(yaziya_dok(self.asr, []), [])


if __name__ == "__main__":
    unittest.main()
