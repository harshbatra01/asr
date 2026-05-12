from __future__ import annotations

import re
import unicodedata


SPELLING_NORMALIZATIONS = {
    "koromangala": "koramangala",
    "kora mangala": "koramangala",
    "white field": "whitefield",
    "electroniccity": "electronic city",
    "btm": "btm layout",
    "hebbala": "hebbal",
    "indira nagar": "indiranagar",
    "malle shwaram": "malleswaram",
    "malleshwaram": "malleswaram",
    "raja rajeshwari nagar": "rajarajeshwarinagar",
    "rajarajeshwari nagar": "rajarajeshwarinagar",
    "thalagattapura": "thalaghattapura",
}


LOCALITY_ALIASES = {
    "banashankari": ("बना शंकरी", "बनशंकरी"),
    "bellandur": ("बेलेंदर", "बेलंदूर", "बेलंदुर"),
    "bommanahalli": ("बोमा ना हाल", "बोम्मनहल्ली", "बोमनहल्ली"),
    "electronic city": ("electronics city", "इलेक्ट्रॉनिक city", "इलेक्ट्रॉनिक्स city"),
    "hebbal": ("हेब्बल", "hebbdol", "hebdol"),
    "indiranagar": ("इंदिरा नगर", "indira nagar"),
    "jayanagar": ("जया नगर", "jay nagar", "jaya nagar"),
    "koramangala": ("कोरमंगला", "koromangala", "kora mangala"),
    "kr puram": ("k r puram", "k r brom", "के आर पुरम"),
    "marathahalli": ("मारथाली", "मराठाहल्ली", "marathalli"),
    "peenya": ("पीन्या", "pinya"),
    "rajajinagar": ("राजा जी नगर", "raja ji nagar"),
    "sarjapur road": ("शाहजहांपुर road", "सरजापुर road", "sarjapur"),
    "silk board": ("silkboard",),
    "whitefield": ("white field",),
    "yelahanka": ("येलहंका", "यह अहंकार", "yelahanka new town"),
    "yeshwanthpur": ("यशवन्तपुर", "यशवंतपुर", "yeshwantpur"),
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()

    for source, target in SPELLING_NORMALIZATIONS.items():
        text = re.sub(rf"\b{re.escape(source)}\b", target, text)

    return text


def locality_variants(locality: str) -> tuple[str, ...]:
    normalized = normalize_text(locality)
    aliases = LOCALITY_ALIASES.get(normalized, ())
    return tuple(dict.fromkeys((normalized, *(normalize_text(alias) for alias in aliases))))
