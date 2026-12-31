"""Whisper'ı CTranslate2 ile çalıştırır: aynı ağırlıklar, transformers'tan hızlı çözme (canlı hat).

    klasor = cevir("…/turbo_tr_v1/model", "/content/turbo_tr_v1_ct2")   # bir kez
    stt = HizliSTT(klasor, "…/turbo_tr_v1/model")
    metin = stt(dizi16)                                                 # 16 kHz float32, en çok 30 sn

CTranslate2'nin hazır paketi CUDA 12 ister; Colab CUDA 13 kullandığı için kitaplıklar pip ile kurulur:
    pip install ctranslate2 nvidia-cublas-cu12 nvidia-cudnn-cu12
"""

import ctypes
import glob
import os

from yaziya_dok import GK_CANLI, SINIR


def cuda12_yukle():
    """pip ile kurulan CUDA 12 kitaplıklarını sürece yükler; ctranslate2'den önce çağrılır. Yüklenen sayıyı döndürür."""
    try:
        import nvidia
    except ImportError:
        return 0
    n = 0
    for kok in nvidia.__path__:
        for desen in ("cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn*.so.9"):
            for yol in sorted(glob.glob(os.path.join(kok, desen))):
                ctypes.CDLL(yol, mode=ctypes.RTLD_GLOBAL)
                n += 1
    return n


def cevir(model, hedef, nicem="float16"):
    """Hugging Face Whisper klasörünü CTranslate2 biçimine çevirir; varsa dokunmaz."""
    if not os.path.exists(os.path.join(hedef, "model.bin")):
        from ctranslate2.converters import TransformersConverter
        TransformersConverter(model).convert(hedef, quantization=nicem, force=True)
    return hedef


class HizliSTT:
    def __init__(self, klasor, islemci, aygit="cuda", nicem="float16", isin=2):
        """klasor: cevir() çıktısı; islemci: tokenizer ve öznitelik ayarının okunacağı HF modeli.
        isin: ışın genişliği. 1, FLEURS'te WER'i 0,3 puan bozuyor; 2, ~0,04 sn karşılığında bunun çoğunu geri alıyor."""
        cuda12_yukle()
        import ctranslate2
        from transformers import WhisperFeatureExtractor, WhisperTokenizerFast
        self._ct2, self._aygit, self.isin = ctranslate2, aygit, isin
        self.model = ctranslate2.models.Whisper(klasor, device=aygit, compute_type=nicem)
        self.oz = WhisperFeatureExtractor.from_pretrained(islemci)
        self.tok = WhisperTokenizerFast.from_pretrained(islemci)
        self.istem = self.tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|tr|>", "<|transcribe|>", "<|notimestamps|>"])

    def coz(self, diziler):
        """Birden çok kaydı tek seferde yazıya döker."""
        import numpy as np
        if any(len(d) > SINIR for d in diziler):
            raise ValueError("30 sn'den uzun kayıt; konusma_sonu 28 sn'de böler")
        mel = self.oz(diziler, sampling_rate=16000, return_tensors="pt", device=self._aygit).input_features
        mel = np.ascontiguousarray(mel.cpu().numpy(), dtype=np.float32)
        cikti = self.model.generate(self._ct2.StorageView.from_array(mel), [self.istem] * len(diziler), beam_size=self.isin,
                                    no_repeat_ngram_size=GK_CANLI["no_repeat_ngram_size"], max_length=448)
        return [self.tok.decode(c.sequences_ids[0], skip_special_tokens=True).strip() for c in cikti]

    def __call__(self, dizi):
        return self.coz([dizi])[0]
