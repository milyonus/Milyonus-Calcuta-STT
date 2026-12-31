"""ses_kanali testleri. numpy yoksa atlanır; ffmpeg varsa G.711 gerçek kodlayıcıyla karşılaştırılır."""

import contextlib
import io
import shutil
import subprocess
import unittest

import ses_kanali as sk

try:
    import numpy as np
except ImportError:
    np = None

SR = 16000


def ton(hz, sn=1.0, genlik=0.3, sr=SR):
    return (genlik * np.sin(2 * np.pi * hz * np.arange(int(sn * sr)) / sr)).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


@unittest.skipIf(np is None, "numpy yok")
class TestSesKanali(unittest.TestCase):
    def test_oz_test(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sk.oz_test()

    def test_bant_tonlarla(self):
        def kazanc_db(hz):
            y = sk.telefon_kanali(ton(hz), kodek=None)
            return 20 * np.log10(rms(y[2000:-2000]) / rms(ton(hz)) + 1e-12)
        self.assertAlmostEqual(kazanc_db(1000), 0, delta=0.2)
        self.assertAlmostEqual(kazanc_db(300), -3, delta=0.5)
        self.assertAlmostEqual(kazanc_db(3400), -3, delta=0.5)
        self.assertLess(kazanc_db(100), -30)
        self.assertLess(kazanc_db(5000), -80)  # 3 kHz'e katlanmamalı

    def test_yeniden_ornekle_genligi_korur(self):
        for cikis in (8000, 48000):
            y = sk.yeniden_ornekle(ton(1000), SR, cikis)
            self.assertEqual(len(y), cikis)
            beklenen = ton(1000, sr=cikis)
            self.assertLess(np.abs(y - beklenen)[cikis // 10:-cikis // 10].max(), 0.005)

    def test_uzunluk_ve_hizalama(self):
        for n in (1, 159, 16001, 47999):
            self.assertEqual(len(sk.telefon_kanali(np.zeros(n, dtype=np.float32))), n)
        self.assertEqual(len(sk.telefon_kanali(np.zeros(0, dtype=np.float32))), 0)
        self.assertEqual(len(sk.telefon_kanali(ton(1000, sr=44100), 44100)), 44100)
        darbe = np.zeros(SR, dtype=np.float32)
        darbe[8000] = 0.9
        self.assertLessEqual(abs(int(np.argmax(np.abs(sk.telefon_kanali(darbe)))) - 8000), 2)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg yok")
    def test_g711_ffmpeg_ile_ayni(self):
        pcm = np.arange(-32767, 32768, 7, dtype="<i2")

        def ff(girdi, *arg):
            return subprocess.run(["ffmpeg", "-v", "error", *arg, "-"], input=girdi, stdout=subprocess.PIPE, check=True).stdout
        kod = ff(pcm.tobytes(), "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-f", "mulaw")
        geri = np.frombuffer(ff(kod, "-f", "mulaw", "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-f", "s16le"), dtype="<i2")
        bizim = np.rint(sk.g711_mu_law(pcm / 32767) * 32768).astype(int)
        # Karar eşiklerinde yuvarlama farkı olabilir; değerler aynı kod tablosundan gelmeli
        self.assertTrue(set(bizim.tolist()) <= set(geri.tolist()))
        self.assertGreater(np.mean(bizim == geri), 0.97)

    def test_gurultu_seviyesi(self):
        x = ton(1000, 4)
        temiz = sk.telefon_kanali(x, kodek=None)
        for snr in (5, 20):
            g = sk.telefon_kanali(x, kodek=None, gurultu_snr_db=snr, tohum=0) - temiz
            self.assertAlmostEqual(20 * np.log10(rms(temiz) / rms(g)), snr, delta=0.7)

    def test_paket_kaybi_orani(self):
        x = np.ones(sk._CERCEVE * 20000)
        for oran, ort in ((0.05, 2.0), (0.2, 4.0), (0.5, 1.0)):
            y = sk._paket_kaybi(x, oran, ort, np.random.default_rng(0))
            kayip = y.reshape(-1, sk._CERCEVE)[:, 0] < 1
            self.assertAlmostEqual(kayip.mean(), oran, delta=0.15 * oran)
            kesinti = np.sum(np.diff(kayip.astype(int)) == 1)
            self.assertAlmostEqual(kayip.sum() / kesinti, ort, delta=0.15 * ort)

    def test_amr_benzeri_bozar_ama_yok_etmez(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(8000) * 0.1
        self.assertLess(rms(sk._amr_benzeri(x, 1e-6) - x), 1e-6)  # ince adım = aynı sinyal
        snr = [20 * np.log10(rms(x) / rms(sk._amr_benzeri(x, a) - x)) for a in (0.4, 0.8, 1.2)]
        self.assertTrue(snr[0] > snr[1] > snr[2] > 3, snr)

    def test_tohum(self):
        a, b, c = (sk.telefon_kanali(ton(500), gurultu_snr_db=10, paket_kaybi=0.1, tohum=t) for t in (3, 3, 4))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_hatali_girdi(self):
        x = ton(500)
        for kotu in (lambda: sk.telefon_kanali(np.stack([x, x])),
                     lambda: sk.telefon_kanali((x * 32767).astype(np.int16)),
                     lambda: sk.telefon_kanali(x, kodek="opus"),
                     lambda: sk.telefon_kanali(x, paket_kaybi=3)):
            self.assertRaises(ValueError, kotu)


if __name__ == "__main__":
    unittest.main()
