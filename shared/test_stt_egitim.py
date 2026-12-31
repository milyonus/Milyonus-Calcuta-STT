import os
import tempfile
import unittest

import stt_egitim as e

try:
    import numpy as np
except ImportError:
    np = None

SHARED = os.path.dirname(os.path.abspath(__file__))


class TestVeri(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(os.path.join(SHARED, "..", "data_collection", "cagri_test_seti_v0", "senaryolar.tsv")),
                         "senaryolar.tsv açık pakette yok")
    def test_test_cumleleri(self):
        y = e.test_cumleleri(SHARED, os.path.join(SHARED, "..", "data_collection", "cagri_test_seti_v0"),
                             ["FLEURS'tan bir cümle."])
        self.assertGreater(len(y), 250)       # 82 + 184 + 1, normalizasyonda çakışanlar hariç
        self.assertIn("fleurstan bir cümle", y)

    def test_cv_oku(self):
        k = self.enterContext(tempfile.TemporaryDirectory())
        sat = {"validated": [("a", "1.mp3", 'Tek "tırnaklı cümle'), ("a", "2.mp3", 'tek tırnaklı cümle.'),
                             ("a", "3.mp3", "Çok kısa süre"), ("a", "4.mp3", "Yasak cümle!"), ("a", "5.mp3", "İkinci cümle"),
                             ("a", "6.mp3", "Üçüncü cümle"), ("d", "7.mp3", "Dev kişisi"), ("t", "8.mp3", "Test kişisi"),
                             ("b", "9.mp3", "uzun " * 40), ("b", "1.mp3", "Dev kişisi.")],
               "dev": [("d", "7.mp3", "Dev kişisi"), ("t", "10.mp3", "İkisinde de var")], "test": [("t", "8.mp3", "Test kişisi")]}
        for ad, s in sat.items():
            with open(f"{k}/{ad}.tsv", "w", encoding="utf-8") as f:
                f.write("client_id\tpath\tsentence\n" + "".join("\t".join(x) + "\n" for x in s))
        with open(f"{k}/clip_durations.tsv", "w") as f:
            f.write("clip\tduration[ms]\n" + "".join(f"{i}.mp3\t{500 if i == 3 else 3000}\n" for i in range(1, 11)))
        egitim, dev, dokum = e.cv_oku(k, {"yasak cümle"}, konusmaci_tavani=2)
        self.assertEqual({x["konusmaci"] for x in egitim}, {"a"})
        self.assertEqual([x["metin"] for x in dev], ["Dev kişisi"])
        self.assertEqual((dokum["alındı"], dokum["süre"], dokum["test cümlesi"], dokum["dev/test konuşmacısı"],
                          dokum["sese göre metin çok uzun"], dokum["doğrulama cümlesi"]), (2, 1, 1, 2, 1, 1))
        self.assertEqual(dokum.get("tekrar", 0) + dokum.get("konuşmacı tavanı", 0), 2)

    def test_paketle(self):
        kayit = [{"yol": i, "metin": f"c{i}", "sure_sn": 4.0, "konusmaci": f"k{i % 3}"} for i in range(300)]
        kayit += [{"yol": 900 + i, "metin": "f", "sure_sn": 10.0, "konusmaci": None} for i in range(5)]
        p = e.paketle(kayit)
        self.assertEqual(sorted(k["yol"] for q in p for k in q), sorted(k["yol"] for k in kayit))
        self.assertEqual(p, e.paketle(kayit))          # kaldığı yerden devam için aynı sıra şart
        for q in p:
            self.assertEqual(len({k["konusmaci"] for k in q}), 1)
            self.assertLessEqual(sum(k["sure_sn"] for k in q) + e.ARA_SN * (len(q) - 1), 28)
        self.assertTrue(all(len(q) == 1 for q in p if q[0]["konusmaci"] is None))
        self.assertLess(len(p), 160)

    def test_son_kontrol_noktasi(self):
        k = self.enterContext(tempfile.TemporaryDirectory())
        self.assertIsNone(e.son_kontrol_noktasi(k + "/yok"))
        for n, dosyalar in ((200, 4), (1000, 4), (1200, 2)):      # 1200 yarım kalmış
            os.mkdir(f"{k}/checkpoint-{n}")
            for d in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors")[:dosyalar]:
                open(f"{k}/checkpoint-{n}/{d}", "w").close()
        self.assertEqual(os.path.basename(e.son_kontrol_noktasi(k)), "checkpoint-1000")


@unittest.skipIf(np is None, "numpy yok")
class TestSes(unittest.TestCase):
    def test_paket_sesi(self):
        x = e.paket_sesi([{"yol": 1}, {"yol": 2}], lambda y: np.full(16000, y, dtype=np.float32))
        self.assertEqual((len(x), x.dtype, x[0], x[-1], x[16100]), (36800, np.float32, 1, 2, 0))

    def test_artir(self):
        x = np.random.default_rng(1).normal(0, 0.1, 32000).astype(np.float32)
        ciktilar = [e.artir(x, np.random.default_rng([0, i])) for i in range(60)]
        self.assertTrue(all(len(y) == len(x) and y.dtype == np.float32 for y in ciktilar))
        self.assertTrue(15 <= sum(y is x for y in ciktilar) <= 45)
        np.testing.assert_array_equal(ciktilar[7], e.artir(x, np.random.default_rng([0, 7])))


if __name__ == "__main__":
    unittest.main()
