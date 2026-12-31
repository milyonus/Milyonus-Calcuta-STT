"""
Milyonus-Calcuta · Türkçe metin normalizasyonu (STT ve TTS ortak modülü)

İki ayak da bu modülü kullanır:

    TTS ön işleme   expand_for_tts("Fiyat 100 TL'ye çıktı.")  -> "Fiyat yüz liraya çıktı."
    WER/CER ölçümü  normalize_for_wer("Toplantı 14:30'da!")    -> "toplantı on dört otuzda"

WER hesaplamadan önce referans ve model çıktısının İKİSİ de normalize_for_wer'den
geçirilmelidir; aksi halde "2023" ile "iki bin yirmi üç" ya da "I" ile "ı" farkı
gerçek bir tanıma hatası gibi sayılır.

Yalnızca Python standart kütüphanesini kullanır (Colab'da ve yerelde aynı çalışır).
Bu bir v0'dır: her yeni kural eval_sets/tr_zor_test.tsv'ye bir örnekle birlikte eklenmeli
ve test_turkish_text.py çalıştırılmalıdır.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "tr_lower",
    "number_to_words",
    "ordinal_to_words",
    "read_number",
    "attach_suffix",
    "expand_for_tts",
    "normalize_for_wer",
    "fit_charset",
    "LEXICON",
    "ABBREVIATIONS",
    "CODE_DIGIT_MODE",
    "DIGIT_CONTEXTS",
    "FREYA_CHARS",
]

# ---------------------------------------------------------------------------
# Harf yardımcıları
# ---------------------------------------------------------------------------

VOWELS = set("aeıioöuüâîû")
BACK_VOWELS = set("aıouâû")
VOICELESS = set("fstkçşhp")  # "fıstıkçı şahap"


def tr_lower(text: str) -> str:
    """Türkçe küçük harf. str.lower() 'I' harfini 'i' yapar; doğrusu 'ı'dır."""
    return text.replace("I", "ı").replace("İ", "i").lower()


# ---------------------------------------------------------------------------
# Sayılar
# ---------------------------------------------------------------------------

_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_SCALES = ((10**12, "trilyon"), (10**9, "milyar"), (10**6, "milyon"), (10**3, "bin"))

_ORDINAL = {
    "sıfır": "sıfırıncı", "bir": "birinci", "iki": "ikinci", "üç": "üçüncü", "dört": "dördüncü",
    "beş": "beşinci", "altı": "altıncı", "yedi": "yedinci", "sekiz": "sekizinci",
    "dokuz": "dokuzuncu", "on": "onuncu", "yirmi": "yirminci", "otuz": "otuzuncu",
    "kırk": "kırkıncı", "elli": "ellinci", "altmış": "altmışıncı", "yetmiş": "yetmişinci",
    "seksen": "sekseninci", "doksan": "doksanıncı", "yüz": "yüzüncü", "bin": "bininci",
    "milyon": "milyonuncu", "milyar": "milyarıncı", "trilyon": "trilyonuncu",
}


def _below_thousand(n: int) -> list[str]:
    words = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        if hundreds > 1:
            words.append(_ONES[hundreds])
        words.append("yüz")  # "bir yüz" denmez
    tens, ones = divmod(rest, 10)
    if tens:
        words.append(_TENS[tens])
    if ones:
        words.append(_ONES[ones])
    return words


def number_to_words(n: int) -> str:
    """1250000 -> 'bir milyon iki yüz elli bin'."""
    if n == 0:
        return "sıfır"
    if n < 0:
        return "eksi " + number_to_words(-n)
    words: list[str] = []
    for value, name in _SCALES:
        count, n = divmod(n, value)
        if count:
            if not (value == 1000 and count == 1):  # "bir bin" denmez
                words.append(number_to_words(count))
            words.append(name)
    words.extend(_below_thousand(n))
    return " ".join(words)


def ordinal_to_words(n: int) -> str:
    """21 -> 'yirmi birinci'."""
    words = number_to_words(n).split()
    words[-1] = _ORDINAL[words[-1]]
    return " ".join(words)


def _parse_number(token: str) -> tuple[int, str]:
    """'1.250,50' -> (1250, '50'). Türkçede nokta binlik, virgül ondalık ayırıcıdır."""
    int_part, _, frac = token.partition(",")
    return int(int_part.replace(".", "")), frac


def _read_fraction(frac: str) -> str:
    """Ondalık kısım: '5' -> 'beş', '05' -> 'sıfır beş', '50' -> 'elli'."""
    rest = frac.lstrip("0")
    parts = ["sıfır"] * (len(frac) - len(rest))
    if rest:
        parts.append(number_to_words(int(rest)))
    return " ".join(parts)


def read_number(token: str, negative: bool = False) -> str:
    """'3,5' -> 'üç virgül beş', '1.250.000' -> 'bir milyon iki yüz elli bin'."""
    integer, frac = _parse_number(token)
    words = number_to_words(integer)
    if frac:
        words += " virgül " + _read_fraction(frac)
    return ("eksi " + words) if negative else words


# ---------------------------------------------------------------------------
# Ek uyumu
# ---------------------------------------------------------------------------

_INVARIANT_TAILS = ("ki", "ken")  # "-ki" ve "-ken" ünlü uyumuna girmez
_GENITIVE = {"ın", "in", "un", "ün"}


def _harmonize_vowel(prev: str | None, v: str) -> str:
    if prev is None:
        return v
    if v in "ea":  # iki yönlü uyum
        return "a" if prev in BACK_VOWELS else "e"
    if v in "ıiuü":  # dört yönlü uyum
        if prev in "aıâ":
            return "ı"
        if prev in "eiî":
            return "i"
        if prev in "ouû":
            return "u"
        if prev in "öü":
            return "ü"
    return v  # "-yor" içindeki 'o' gibi değişmeyen ünlüler


def attach_suffix(phrase: str, suffix: str | None) -> str:
    """
    Yazıda kesme işaretiyle ayrılan eki, okunuşun son kelimesine ses uyumuyla bağlar.

        attach_suffix("dört", "e")           -> "dörde"     (yumuşama)
        attach_suffix("yüz lira", "ye")      -> "yüz liraya" (TL'ye -> liraya: ek yeniden uyumlanır)
        attach_suffix("dolar", "nin")        -> "doların"   (USD'nin: kaynaştırma ünsüzü düşer)
        attach_suffix("iki bin yirmi üç", "teki") -> "iki bin yirmi üçteki"

    Yazarın eki doğru yazdığı durumda sonuç değişmez; okunuş değiştiğinde
    (TL -> lira, USD -> dolar, km -> kilometre) ek yeni okunuşa uydurulur.
    """
    if not suffix:
        return phrase
    head, sep, word = phrase.rpartition(" ")
    base = tr_lower(word)
    suf = tr_lower(suffix)

    tail = ""
    for t in _INVARIANT_TAILS:
        if suf.endswith(t):
            suf, tail = suf[: -len(t)], t
            break

    if suf:
        ends_vowel = base[-1] in VOWELS
        # Kaynaştırma ünsüzü (y / n / s)
        if ends_vowel and suf[0] in VOWELS:
            if suf[1:3] == "nc":  # 6'ıncı -> altıncı
                suf = suf[1:]
            elif suf in _GENITIVE:
                suf = "n" + suf
            else:
                suf = "y" + suf
        elif (not ends_vowel and len(suf) > 1 and suf[1] in VOWELS
              and (suf[0] in "yn" or re.fullmatch(r"s[ıiuü](n.*)?", suf))):
            suf = suf[1:]
        # Ünsüz benzeşmesi: -da/-ta, -ca/-ça
        first = suf[0]
        if first in "dt":
            suf = ("t" if base[-1] in VOICELESS else "d") + suf[1:]
        elif first in "cç":
            suf = ("ç" if base[-1] in VOICELESS else "c") + suf[1:]
        # Ünlü uyumu
        prev = next((c for c in reversed(base) if c in VOWELS), None)
        out = []
        for ch in suf:
            if ch in VOWELS:
                ch = _harmonize_vowel(prev, ch)
                prev = ch
            out.append(ch)
        suf = "".join(out)
        # Ünsüz yumuşaması (sayılarda yalnızca "dört")
        if suf[0] in VOWELS and base == "dört":
            word = word[:-1] + "d"

    return head + sep + word + suf + tail


# ---------------------------------------------------------------------------
# Sözlükler (ürün geliştikçe büyütülecek)
# ---------------------------------------------------------------------------

# Telaffuz sözlüğü: yabancı terimler ve kelime gibi okunan kısaltmalar.
LEXICON: dict[str, str] = {
    "fine-tune": "fayn tyun",
    "API": "ey pi ay",
    "GitHub": "githab",
    "NATO": "nato",
    "TÜBİTAK": "tübitak",
    "ASELSAN": "aselsan",
    "ODTÜ": "odtü",
    "UNESCO": "unesko",
    "IBAN": "iban",
}

# Noktalı kısaltmalar. True: cümle sonunda gelebilir (noktası korunur).
ABBREVIATIONS: dict[str, tuple[str, bool]] = {
    "Dr.": ("doktor", False),
    "Prof.": ("profesör", False),
    "Doç.": ("doçent", False),
    "Av.": ("avukat", False),
    "Sn.": ("sayın", False),
    "No.": ("numara", False),
    "Cad.": ("caddesi", False),
    "Sok.": ("sokak", False),  # "1453. Sok." da doğru okunsun diye "sokağı" değil
    "Sk.": ("sokak", False),
    "Mah.": ("mahallesi", False),
    "Mh.": ("mahallesi", False),
    "Blv.": ("bulvarı", False),
    "Bulv.": ("bulvarı", False),
    "Apt.": ("apartmanı", False),
    "örn.": ("örneğin", False),
    "bkz.": ("bakınız", False),
    "yy.": ("yüzyıl", False),
    "T.C.": ("te ce", False),
    "vb.": ("ve benzeri", True),
    "vs.": ("vesaire", True),
    "vd.": ("ve diğerleri", True),
    "A.Ş.": ("anonim şirketi", True),
    "Ltd.": ("limited", True),
    "Şti.": ("şirketi", True),
}

# Harf adları (TDK). "H" için "ha", "K" için "ka" tercih edilirse burası değiştirilir.
_LETTERS = {
    "A": "a", "B": "be", "C": "ce", "Ç": "çe", "D": "de", "E": "e", "F": "fe", "G": "ge",
    "Ğ": "yumuşak ge", "H": "he", "I": "ı", "İ": "i", "J": "je", "K": "ke", "L": "le",
    "M": "me", "N": "ne", "O": "o", "Ö": "ö", "P": "pe", "R": "re", "S": "se", "Ş": "şe",
    "T": "te", "U": "u", "Ü": "ü", "V": "ve", "Y": "ye", "Z": "ze",
    "Q": "kü", "W": "dabılyu", "X": "iks",
}

# Para birimi: (birim, alt birim). TDK yazımı "avro"; "euro" tercih edilirse değiştir.
_CURRENCY = {
    "TL": ("lira", "kuruş"), "tl": ("lira", "kuruş"), "₺": ("lira", "kuruş"),
    "USD": ("dolar", "sent"), "$": ("dolar", "sent"),
    "EUR": ("avro", "sent"), "€": ("avro", "sent"),
    "GBP": ("sterlin", "peni"), "£": ("sterlin", "peni"),
}

_UNITS = {
    "km": "kilometre", "cm": "santimetre", "mm": "milimetre", "kg": "kilogram",
    "gr": "gram", "lt": "litre", "ml": "mililitre", "KB": "kilobayt", "MB": "megabayt",
    "GB": "gigabayt", "TB": "terabayt", "°C": "derece", "sn": "saniye", "dk": "dakika",
    "m²": "metrekare", "m2": "metrekare", "m³": "metreküp", "m3": "metreküp",
    "km/s": "kilometre bölü saat", "km/sa": "kilometre bölü saat",
}

# Harf harf değil, dildeki yerleşik biçimiyle okunan kısa kodlar (yalnızca TTS'te; WER'e girmez).
_SHORT_CODES = {"MP3": "em pi üç", "MP4": "em pi dört", "4.5G": "dört buçuk ge", "4,5G": "dört buçuk ge"}

# Büyük harfle başlasa da önündeki "2." sıra sayısıdır: "2. Dünya Savaşı", "2. Taksit".
# Liste dışındaki büyük harfli kelimeden önce nokta cümle sonu sayılır: "Kalan ürün 7. Sonra…".
# Bilinen sınır: "2. Mehmet" gibi bugün de yaygın kişi adları bu yüzden listede yoktur.
_ORDINAL_NOUNS = (
    r"(?:Dünya Sava|Taksit|Yüzyıl|Dönem|Çeyrek|Sınıf|Bölge|Bölüm|Cadde|Sokak|Sokağ|Noter|Şube|Asliye|Ağır Ceza|"
    r"Sulh|Aile Mahkeme|İş Mahkeme|İcra|Tüketici Mahkeme|Kolordu|Ordu(?!evi)|Olağan|Uluslararası|Ulusal|Geleneksel|"
    r"Abdülhami[dt]|Abdülmeci[dt]|Baye[zs]i[dt]|Beyazı[dt]|Elizabeth|Wilhelm|Ramses)\w*"
    r"|(?:Kat|Etap|Kısım|Lig|Grup|Derece)(?:['’]?(?:[ıiuü]|[ae]|[dt][ae]n?))?(?!\w)")

_MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
           "Eylül", "Ekim", "Kasım", "Aralık"]

# Sipariş/kargo kodundaki rakamlar: "cift" -> "on iki, otuz dört", "tek" -> "bir iki üç dört".
# Varsayılan "cift": daha kısa sürer; çiftler arasına konan virgül "yirmi, bir" ile
# "yirmi bir" karışmasını önler.
CODE_DIGIT_MODE = "cift"

# Ardından gelen sayının rakam rakam okunacağı kelimeler: (kelime deseni, en az hane sayısı).
# "numara" için sınır 5'tir; "12 numara", "numara 1453" gibi kapı numaraları sayı olarak okunur.
# Bilinen sınır: "kodu 1500 kişi kullandı" da rakam rakam okunur.
# "posta kodu 34710" ve "alan kodu 212" hariçtir: günlük dilde sayı olarak söylenirler.
DIGIT_CONTEXTS: dict[str, tuple[str, int]] = {
    "hane": (r"hane(?:si|leri|m|niz)?", 3),
    "şifre": (r"şifre(?:si|m|n|miz|niz)?", 3),
    "kod": (r"(?<!posta )(?<!alan )(?<!ülke )kod(?:u|um|un|umuz|unuz)?", 3),
    "pin": (r"pin(?:['’]?(?:i|im|in|iniz))?", 3),
    "numara": (r"numara(?:sı|ları|m|n|mız|nız)?", 5),
}

# E-posta ve web adreslerinde özel okunan parçalar. Diğer parçalar kelime gibi
# okunabiliyorsa olduğu gibi, okunamıyorsa harf harf verilir.
_NET_WORDS = {"www": "ve ve ve", "com": "kom", "tr": "te re", "co": "ko"}
_NET_SYMBOLS = {"@": "et", ".": "nokta", "-": "tire", "_": "alt çizgi", "+": "artı", "/": "bölü"}

# ---------------------------------------------------------------------------
# Düzenli ifadeler
# ---------------------------------------------------------------------------

_SUF = r"(?:['’](?P<suf>[^\W\d_]+))?"
_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"
_NOT_LETTER = r"(?![^\W\d_])"
_NEG = r"(?:(?<![\w.,])(?P<neg>-))?"


def _alt(keys) -> str:
    return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))


_ABBR_RE = re.compile(r"(?<![\w.])(?P<abbr>" + _alt(ABBREVIATIONS) + r")")
_DATE_ISO_RE = re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)" + _SUF)
_DATE_RE = re.compile(
    r"(?<![\d.,/])(?P<d>\d{1,2})(?P<sep>[./])(?P<m>\d{1,2})(?P=sep)(?P<y>\d{4})(?!\d)" + _SUF)
_TIME_RE = re.compile(r"(?<![\d:])(?P<h>\d{1,2}):(?P<m>\d{2})(?![\d:])" + _SUF)
_RANGE_RE = re.compile(r"(?<=\d)\s?[-–]\s?(?=\d)")
_SCALE = r"(?:bin|milyon|milyar|trilyon)"
_CUR_POST_RE = re.compile(
    _NEG + r"(?<![\w.,])(?P<num>" + _NUM + r")\s?(?P<cur>" + _alt(_CURRENCY) + r")" + _NOT_LETTER + _SUF)
_CUR_PRE_RE = re.compile(
    _NEG + r"(?P<cur>₺|\$|€|£)\s?(?P<num>" + _NUM + r")(?:\s(?P<scale>" + _SCALE + r"))?" + _NOT_LETTER + _SUF)
_PCT_PRE_RE = re.compile(_NEG + r"%\s?(?P<neg2>-)?(?P<num>" + _NUM + r")" + _NOT_LETTER + _SUF)
_PCT_POST_RE = re.compile(_NEG + r"(?<![\w.,])(?P<num>" + _NUM + r")\s?%" + _SUF)
_UNIT_RE = re.compile(
    _NEG + r"(?<![\w.,])(?P<num>" + _NUM + r")\s?(?P<unit>" + _alt(_UNITS) + r")(?!\w)" + _SUF)
# Sayı yazıyla bitiyorsa birim ayrı kalır: "15 bin TL", "iki buçuk milyon ₺", "200 bin km".
_WORD_UNIT_RE = re.compile(
    r"(?<!\w)(?P<word>(?i:" + _alt([w for w in _ONES + _TENS if w] + ["yüz", "buçuk", "bin", "milyon", "milyar", "trilyon"])
    + r"))\s(?P<unit>" + _alt([*_CURRENCY, *_UNITS]) + r")(?!\w)" + _SUF)
# Noktalı ondalık: "1.5 GB", "2.5 milyon", "%3.5". Tek haneliyse birim olmasa da saat ya da binlik olamaz.
_DOT_DECIMAL_RE = re.compile(
    r"(?<![\w.,])(?P<int>\d+)\.(?P<frac>\d(?![\w]|[.,]\d)|\d{1,2}(?=\s?(?:%|(?:" + _alt([*_CURRENCY, *_UNITS]) + "|" + _SCALE
    + r")(?!\w))))")
_PCT_DOT_RE = re.compile(r"((?:%|₺|\$|€|£)\s?-?\d+)\.(\d{1,2})(?![\w]|[.,]\d)")
# Birimsiz "14.30": saat ya da "on iki elli" gibi ikili okunur.
_DOT_PAIR_RE = re.compile(r"(?<![\w.,])(?P<h>\d+)\.(?P<m>\d{2})(?![\w/]|[.,]\d)" + _SUF)
_DOT_TIME_RANGE_RE = re.compile(
    r"(?<![\w.,/])([01]?\d|2[0-4])\.([0-5]\d) ?[-–] ?([01]?\d|2[0-4])\.([0-5]\d)(?![\w/]|[.,]\d)")
_ORDINAL_RE = re.compile(r"(?<![\w.,])(?P<num>\d+)\.(?=\s+[a-zçğıöşüâîû])")
_ORDINAL_UPPER_RE = re.compile(
    r"(?<![\w.,])(?<!numara )(?<!daire )(?<!kat )(?<!Kat )(?P<num>\d{1,3})\.(?=\s+(?:" + _ORDINAL_NOUNS + r")(?!\s*:?\s*\d))")
_SHORT_CODE_RE = re.compile(
    r"(?<![\w.,-])(?P<code>4[.,]5G|[A-ZÇĞİÖŞÜ]{1,3}\d{1,3}|\d{1,3}[A-ZÇĞİÖŞÜ]{1,2})(?![\w-])" + _SUF)
_NUMBER_RE = re.compile(r"(?<![\w.,])(?P<neg>-)?(?P<num>" + _NUM + r")" + _NOT_LETTER + _SUF)
_ACRONYM_RE = re.compile(r"(?<![\w.])(?P<acr>[A-ZÇĞİÖŞÜ]{2,5})(?!\w)" + _SUF)


def _lexicon_re(lexicon: dict[str, str]):
    return re.compile(r"(?<!\w)(?P<key>" + _alt(lexicon) + r")(?!\w)" + _SUF)


_TLD = r"(?:com|net|org|edu|gov|info|biz|co|io|tr)"
_DOMAIN = r"(?:[\w-]+\.)+" + _TLD + r"(?![\w-])(?!\.\w)"
_EMAIL_RE = re.compile(r"(?<![\w.+-])(?P<net>[\w+-]+(?:\.[\w+-]+)*@(?:[\w-]+\.)+[^\W\d_]{2,}(?!\w))" + _SUF)
_URL_RE = re.compile(
    r"(?<![\w.@-])(?:https?://)?(?P<net>" + _DOMAIN + r"(?:/[\w-]+(?:[./][\w-]+)*)?)/?" + _SUF)
_IBAN_RE = re.compile(r"(?<!\w)TR ?(?P<num>\d{2}(?: ?\d{4}){2,5}(?: ?\d{2})?)(?!\d)" + _SUF)
_PHONE_RE = re.compile(
    r"(?<![\w.,+(])(?P<cc>\+ ?90|0090)?[ .-]?\(?(?P<zero>0)?[ .-]?\(?(?P<area>[2-589]\d{2})\)?"
    r"(?P<s1>[ .-]?)(?P<b>\d{3})(?P<s2>[ .-]?)(?P<c>\d{2})(?P<s3>[ .-]?)(?P<d>\d{2})(?![\d]|[.,]\d)" + _SUF)
# 0850 222 0 333 · 444 0 123 · 444 12 34
_PHONE_SHORT_RE = re.compile(
    r"(?<![\w.,+])(?P<num>0?850 \d{3} \d \d{3}|444 ?\d ?\d{3}|444 \d{2} \d{2})(?![\d]|[.,]\d)" + _SUF)
_PLATE_RE = re.compile(
    r"(?<![\w.,])(?P<city>0[1-9]|[1-7]\d|8[01]) ?(?P<let>[A-PR-VYZ]{1,3}) ?(?P<num>\d{2,5})(?!\w|[.,]\d)" + _SUF)
_CODE_RE = re.compile(
    r"(?<![\w.-])(?=[A-Z\d-]*[A-Z]-?\d)(?P<code>[A-Z\d]+(?:-[A-Z\d]+)*)(?![\w-])" + _SUF)
_TIME_RANGE_RE = re.compile(
    r"(?<![\d:.,])(?P<a>\d{1,2}:\d{2}) ?[-–] ?(?P<b>\d{1,2}:\d{2})(?![\d:])(?:(?P<between>(?= aras))|" + _SUF + ")")
_DATE_RANGE_RE = re.compile(
    r"(?<![\d.,/])(?P<a>\d{1,2}[./]\d{1,2}[./]\d{4}) ?[-–] ?(?P<b>\d{1,2}[./]\d{1,2}[./]\d{4})(?!\d)"
    r"(?:(?P<between>(?= aras))|" + _SUF + ")")
_VERSUS_RE = re.compile(
    r"(?P<before>(?:^|[.?!]\s+|(?<![,\w])\s)[A-ZÇĞİÖŞÜ][^\W\d_]+) vs\. (?=[A-ZÇĞİÖŞÜ][^\W\d_]+)")
_DIGIT_CONTEXT_RES = [
    re.compile(r"(?<!\w)(?P<ctx>" + pattern + r")(?P<sep>\s*[:,]?\s+)(?P<num>"
               + ("" if name == "numara" else r"\d{2,}(?: \d{2,})+|") + r"\d{" + str(least) + r",})(?![\d]|[.,]\d|\s?(?:TL|₺|%))" + _SUF,
               re.IGNORECASE)
    for name, (pattern, least) in DIGIT_CONTEXTS.items()
]
_LONG_DIGITS_RE = re.compile(r"(?<![\w.,])(?<!\d )(?P<num>\d{10,}|0\d{2,})(?![\w]|[.,]\d)" + _SUF)


_DEFAULT_LEXICON_RE = _lexicon_re(LEXICON)

# ---------------------------------------------------------------------------
# Dönüştürücüler
# ---------------------------------------------------------------------------


def _date(m: re.Match) -> str:
    d, mo, y = int(m["d"]), int(m["m"]), int(m["y"])
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return m.group(0)
    return attach_suffix(f"{number_to_words(d)} {_MONTHS[mo - 1]} {number_to_words(y)}", m["suf"])


def _time(m: re.Match) -> str:
    h, mi = int(m["h"]), int(m["m"])
    if h > 24 or mi > 59:
        return m.group(0)
    words = number_to_words(h)
    if mi:
        words += " " + ("sıfır " if mi < 10 else "") + number_to_words(mi)
    return attach_suffix(words, m["suf"])


def _money(m: re.Match) -> str:
    unit, sub = _CURRENCY[m["cur"]]
    integer, frac = _parse_number(m["num"])
    scale = m.groupdict().get("scale")
    if scale:  # "$2,5 milyon" -> "iki virgül beş milyon dolar"
        words = f"{read_number(m['num'])} {scale} {unit}"
    elif len(frac) == 2:
        words = f"{number_to_words(integer)} {unit}"
        if int(frac):
            words += f" {number_to_words(int(frac))} {sub}"
    else:
        words = f"{read_number(m['num'])} {unit}"
    return _sign(m) + attach_suffix(words, m["suf"])


def _sign(m: re.Match) -> str:
    return "eksi " if m["neg"] else ""


def _percent(m: re.Match) -> str:
    negative = m["neg"] or m.groupdict().get("neg2")
    return ("eksi " if negative else "") + "yüzde " + attach_suffix(read_number(m["num"]), m["suf"])


def _dot_pair(m: re.Match) -> str:
    """'14.30' -> 'on dört otuz', '125.50' -> 'yüz yirmi beş elli'."""
    if int(m["h"]) <= 24 and int(m["m"]) <= 59:
        return _time(m)
    return attach_suffix(f"{number_to_words(int(m['h']))} {_read_fraction(m['m'])}", m["suf"])


def _dot_time_range(m: re.Match) -> str:
    """'09.00-18.00' saat aralığıdır; '05.10-10.10' gün.ay da olabilir, dokunulmaz."""
    if any(m[g] == "00" or int(m[g]) > 12 for g in (2, 4)):
        return f"{m[1]}:{m[2]}-{m[3]}:{m[4]}"
    return m.group(0)


def _short_code(m: re.Match) -> str:
    """'A4' -> 'a dört', '5G' -> 'beş ge', 'MP3' -> 'em pi üç'."""
    code = m["code"]
    letters, digits = re.sub(r"\d", "", code), re.sub(r"\D", "", code)
    if letters in _CURRENCY:  # "TL50"
        return attach_suffix(f"{number_to_words(int(digits))} {_CURRENCY[letters][0]}", m["suf"])
    words = _SHORT_CODES.get(code) or " ".join(
        " ".join(_LETTERS[c] for c in part) if part[0].isalpha()
        else _read_fraction(part) if part[0] == "0" else number_to_words(int(part))
        for part in re.findall(r"\d+|\D+", code))
    return attach_suffix(words, m["suf"])


def _read_pairs(digits: str) -> list[str]:
    """'0123' -> ['sıfır bir', 'yirmi üç']. Baştaki sıfırlar kaybolmaz."""
    return [_read_fraction(digits[i:i + 2]) for i in range(0, len(digits), 2)]


def _read_digits(digits: str) -> str:
    """'1234' -> 'bir iki üç dört'."""
    return " ".join(_ONES[int(c)] or "sıfır" for c in digits)


def _phone(m: re.Match) -> str:
    """'0532 123 45 67' -> 'sıfır beş yüz otuz iki, yüz yirmi üç, kırk beş, altmış yedi'."""
    if not (m["cc"] or m["zero"]) and not (m["s1"] and m["s2"] and m["s3"]):
        return m.group(0)  # ayırıcısız 10 hane: telefon olduğu kesin değil
    groups = ["artı doksan"] if m["cc"] else []
    groups.append(("sıfır " if m["zero"] else "") + number_to_words(int(m["area"])))
    groups += [_read_fraction(m[g]) for g in "bcd"]
    return attach_suffix(", ".join(groups), m["suf"])


def _phone_short(m: re.Match) -> str:
    num = m["num"]
    parts = num.split() if num.count(" ") > 1 else [num[:3], *_split_444(num)]
    return attach_suffix(", ".join(_read_fraction(p) for p in parts), m["suf"])


def _split_444(num: str) -> list[str]:
    """Bitişik 4440123 -> 0, 123."""
    rest = num.replace(" ", "")[3:]
    return [rest[0], rest[1:]]


def _iban(m: re.Match) -> str:
    """'TR00 1234 …' -> 'te re sıfır sıfır, on iki otuz dört, …' (dörtlü gruplar, ikişer basamak)."""
    d = m["num"].replace(" ", "")
    groups = [d[:2]] + [d[i:i + 4] for i in range(2, len(d), 4)]
    return attach_suffix("te re " + ", ".join(" ".join(_read_pairs(g)) for g in groups), m["suf"])


def _plate(m: re.Match) -> str:
    """Türk plaka düzeni: 1 harf + 4-5, 2 harf + 3-4, 3 harf + 2-3 rakam."""
    letters, num = m["let"], m["num"]
    if letters in _CURRENCY or letters in _UNITS or len(num) not in {1: (4, 5), 2: (3, 4), 3: (2, 3)}[len(letters)]:
        return m.group(0)
    tail = _read_fraction(num) if len(num) < 4 else " ".join(_read_pairs(num))
    return attach_suffix(
        f"{_read_fraction(m['city'])}, {' '.join(_LETTERS[c] for c in letters)}, {tail}", m["suf"])


def _code(m: re.Match) -> str:
    """'AB123456' -> 'a be, on iki, otuz dört, elli altı'. En az üç rakam ister (MP3, G20 hariç)."""
    code = m["code"]
    letters, digits = re.sub(r"[^A-Z]", "", code), re.sub(r"\D", "", code)
    if len(digits) < 3 or (len(letters) == 1 and len(digits) < 4) or letters in _CURRENCY:
        return m.group(0)
    groups = []
    for part in re.findall(r"[A-Z]+|\d+", code):
        if part[0].isalpha():
            groups.append(" ".join(_LETTERS[c] for c in part))
        elif CODE_DIGIT_MODE == "tek":
            groups.append(_read_digits(part))
        else:
            groups += _read_pairs(part)
    return attach_suffix(", ".join(groups), m["suf"])


def _net_word(word: str) -> str:
    """Adres parçası: kelime gibi okunabiliyorsa kelime, değilse harf harf."""
    if word.isdecimal():  # isdigit "²"yi de kabul eder, int() etmez
        return _read_fraction(word)
    if word in _NET_WORDS:
        return _NET_WORDS[word]
    readable = (len(word) > 2 and any(c in VOWELS for c in word)
                and not re.search(r"[^aeıioöuüâîû]{4}", word))
    if readable or any(_upper_letter(c) not in _LETTERS for c in word):
        return word
    return " ".join(_LETTERS[_upper_letter(c)] for c in word)


def _upper_letter(c: str) -> str:
    return {"i": "İ", "ı": "I"}.get(c, c.upper())


def _net_address(m: re.Match) -> str:
    """'ad.soyad@example.com' -> 'ad nokta soyad et example nokta kom'."""
    address = m["net"].replace("İ", "i").lower()  # adreslerde büyük I, noktalı i'dir
    parts = re.findall(r"\d+|[^\W\d_]+|[@._+/-]", address)
    return attach_suffix(" ".join(_NET_SYMBOLS.get(p) or _net_word(p) for p in parts), m["suf"])


def _range(convert, regex):
    """Saat ve tarih aralığı: 'A'dan B'ye kadar'; ardından 'arası' geliyorsa 'A ile B arası'."""
    def replace(m: re.Match) -> str:
        a, b = regex.fullmatch(m["a"]), regex.fullmatch(m["b"])
        start, end = convert(a), convert(b)
        if start == m["a"] or end == m["b"]:  # geçersiz saat ya da tarih
            return m.group(0)
        if m["between"] is not None:
            return f"{start} ile {end}"
        if m["suf"]:
            suffix = tr_lower(m["suf"])
            if re.fullmatch(r"[dt][ıiuü]r", suffix):  # "09:00-18:00'dir"
                return f"{attach_suffix(start, 'dan')} {attach_suffix(end, 'a')} kadardır"
            if re.fullmatch(r"y?[ae]", suffix):  # "09:00-18:00'e kadar"
                return f"{attach_suffix(start, 'dan')} {attach_suffix(end, suffix)}"
            return f"{start} {attach_suffix(end, suffix)}"
        return f"{attach_suffix(start, 'dan')} {attach_suffix(end, 'a')} kadar"
    return replace


def _address(text: str) -> str:
    """Adres kısaltmaları: No:, D:, K:, Daire:, Kat: ve '12/A' biçimi."""
    text = re.sub(r"(?<!\w)[Nn][Oo]\s?[:.]\s?(?=\d)", "numara ", text)
    text = re.sub(r"(?<!\w)D\s?[:.]\s?(?=\d)", "daire ", text)
    text = re.sub(r"(?<!\w)K\s?[:.]\s?(?=\d)", "kat ", text)
    text = re.sub(r"(?<!\w)(Daire|daire|Kat|kat)\s?:\s?(?=\d)", r"\1 ", text)
    text = re.sub(r"(?<=numara )(\d+)\s?/\s?(?=\d)", r"\1 bölü ", text)
    return re.sub(r"(?<=numara )(\d+)\s?/\s?(?=[A-Z](?!\w))", r"\1 ", text)


def _abbreviation(m: re.Match) -> str:
    spoken, may_end_sentence = ABBREVIATIONS[m["abbr"]]
    if may_end_sentence:
        rest = m.string[m.end():]
        if not rest.strip() or re.match(r"\s+[A-ZÇĞİÖŞÜ]", rest):
            return spoken + "."
    return spoken


def _acronym(m: re.Match) -> str:
    return attach_suffix(" ".join(_LETTERS[c] for c in m["acr"]), m["suf"])


def _mostly_upper(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) >= 0.8


# ---------------------------------------------------------------------------
# Ana fonksiyonlar
# ---------------------------------------------------------------------------


def expand_for_tts(text: str, lexicon: dict[str, str] | None = None,
                   spell_acronyms: bool = True) -> str:
    """
    TTS'e gitmeden önce yazılı biçimi okunuşa çevirir: sayılar, tarihler, saatler,
    para birimleri, yüzdeler, birimler, sıra sayıları, kısaltmalar, telefon, IBAN, plaka,
    sipariş kodu, adres, e-posta/web adresi ve telaffuz sözlüğü.

    Sıra önemlidir: özel desenler (telefon, IBAN, kod…) genel sayı kuralından önce gelir.
    Virgül, TTS için gruplar arasında duraklama işlevi görür.
    Noktalama ve büyük/küçük harf, açılan kısımlar dışında korunur.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\u2212(?=[\d%₺$€£])", "-", text)  # matematik eksisi
    if _mostly_upper(text):  # "DİKKAT KAPILAR KAPANIYOR" harf harf okunmasın
        text = tr_lower(text)

    text = _EMAIL_RE.sub(_net_address, text)
    text = _URL_RE.sub(_net_address, text)
    text = _IBAN_RE.sub(_iban, text)
    text = _PHONE_RE.sub(_phone, text)
    text = _PHONE_SHORT_RE.sub(_phone_short, text)
    text = _PLATE_RE.sub(_plate, text)
    text = _CODE_RE.sub(_code, text)

    lex_re = _DEFAULT_LEXICON_RE if lexicon is None else (_lexicon_re(lexicon) if lexicon else None)
    lex = LEXICON if lexicon is None else lexicon
    if lex_re is not None:
        text = lex_re.sub(lambda m: attach_suffix(lex[m["key"]], m["suf"]), text)

    text = _address(text)
    text = _VERSUS_RE.sub(r"\g<before> versus ", text)
    text = _ABBR_RE.sub(_abbreviation, text)
    text = re.sub(r"(?<=\d\. )caddesi", "cadde", text)  # "1453. Cad." -> "1453. cadde"
    for digits_re in _DIGIT_CONTEXT_RES:
        text = digits_re.sub(lambda m: m["ctx"] + m["sep"] + attach_suffix(
            _read_digits(m["num"].replace(" ", "")), m["suf"]), text)
    text = _LONG_DIGITS_RE.sub(lambda m: attach_suffix(_read_digits(m["num"]), m["suf"]), text)
    text = _DATE_RANGE_RE.sub(_range(_date, _DATE_RE), text)
    text = re.sub(r"(?i)\b(saat(?:i|ler)?\s+(?:[01]?\d|2[0-3]))\.([0-5]\d)(?![\d.]*\d)", r"\1:\2", text)   # "saat 14.30"
    text = _DOT_TIME_RANGE_RE.sub(_dot_time_range, text)
    text = _TIME_RANGE_RE.sub(_range(_time, _TIME_RE), text)
    text = _DATE_ISO_RE.sub(_date, text)
    text = _DATE_RE.sub(_date, text)
    text = _TIME_RE.sub(_time, text)
    text = _DOT_DECIMAL_RE.sub(r"\g<int>,\g<frac>", text)
    text = _PCT_DOT_RE.sub(r"\1,\2", text)
    text = _DOT_PAIR_RE.sub(_dot_pair, text)
    text = _RANGE_RE.sub(" ", text)  # "5-10 kişi" -> "beş on kişi", "2-1" -> "iki bir"
    text = _CUR_POST_RE.sub(_money, text)
    text = _CUR_PRE_RE.sub(_money, text)
    text = _PCT_PRE_RE.sub(_percent, text)
    text = _PCT_POST_RE.sub(_percent, text)
    text = _UNIT_RE.sub(
        lambda m: _sign(m) + attach_suffix(f"{read_number(m['num'])} {_UNITS[m['unit']]}", m["suf"]), text)
    text = _WORD_UNIT_RE.sub(lambda m: m["word"] + " " + attach_suffix(
        _UNITS.get(m["unit"]) or _CURRENCY[m["unit"]][0], m["suf"]), text)
    if spell_acronyms:
        text = _SHORT_CODE_RE.sub(_short_code, text)
    text = _ORDINAL_UPPER_RE.sub(lambda m: ordinal_to_words(int(m["num"])), text)
    text = _ORDINAL_RE.sub(lambda m: ordinal_to_words(int(m["num"])), text)
    text = _NUMBER_RE.sub(
        lambda m: attach_suffix(read_number(m["num"], negative=bool(m["neg"])), m["suf"]), text)
    if spell_acronyms:
        text = _ACRONYM_RE.sub(_acronym, text)
    text = text.replace("&", " ve ")
    return re.sub(r"[ \t]+", " ", text).strip()


# FreyaTTS-small'un karakter sözlüğü (eval_sets/freya_char_vocab.json). Model bunun
# dışındaki her karakteri "bilinmeyen" sayar; '!' ve 'î/û' da buna dahildir.
FREYA_CHARS = frozenset(
    " %&'+,-./0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnoprstuvwxyz"
    "ÇÖÜáâçöúüğİıŞş’€")

_CHAR_MAP = {
    "!": ".", "î": "i", "û": "u", "Î": "İ", "Û": "U", "Â": "A", "Ğ": "ğ", "q": "k",
    "…": "...", "–": ",", "—": ",", "(": ", ", ")": ", ", "[": ", ", "]": ", ",
    "‘": "'", "´": "'", "`": "'", "@": " et ", "=": " eşittir ", "_": " ",
    "\n": " ", "\t": " ", "\u00a0": " ",
}


def fit_charset(text: str, chars: frozenset[str] = FREYA_CHARS) -> str:
    """
    expand_for_tts'ten SONRA, yalnızca karakter sözlüğü sınırlı modeller için çağrılır.
    Sözlük dışı karakteri en yakın karşılığına çevirir, karşılığı yoksa siler.
    """
    text = unicodedata.normalize("NFC", text)
    if "!" not in chars:
        text = re.sub(r"[!?]*\?[!?]*", "?", text)  # "?!" -> "?"
        text = re.sub(r"!+", "!", text)
    out = []
    for ch in text:
        if ch not in chars:
            ch = _CHAR_MAP.get(ch) or unicodedata.normalize("NFKD", ch)
        out.append("".join(c for c in ch if c in chars))
    text = "".join(out)
    text = re.sub(r"\s+([,.?:;])", r"\1", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    text = re.sub(r",(?=[.?])", "", text)
    return re.sub(r" {2,}", " ", text).strip(" ,")


_PUNCT_RE = re.compile(r"[^\w\s]|_")
_CIRCUMFLEX = str.maketrans("âîûÂÎÛ", "aiuAIU")


def normalize_for_wer(text: str, expand: bool = True) -> str:
    """
    WER/CER öncesi normalizasyon. Referansa VE model çıktısına aynı şekilde uygulanır:
    sayıları açar, Türkçe küçük harfe çevirir, şapkayı kaldırır (kâr == kar),
    kesme işaretini birleştirir (Ankara'da == ankarada), noktalamayı siler.
    """
    text = unicodedata.normalize("NFC", text)
    if expand:
        text = expand_for_tts(text, spell_acronyms=False)
    text = tr_lower(text).translate(_CIRCUMFLEX)
    text = re.sub(r"['’]", "", text)
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())
