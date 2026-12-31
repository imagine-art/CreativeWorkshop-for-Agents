"""Countries, states and their names, from Natural Earth."""
import difflib
import functools
import json
import os
import re
import sys
import unicodedata

from stop import Stop

STATES = {"usa": "US", "canada": "CA", "brazil": "BR", "india": "IN", "china": "CN", "australia": "AU", "indonesia": "ID", "russia": "RU", "south-africa": "ZA"}
ALSO = {        # names that people use and the data does not have
    "GB": "uk;great britain;britain;england", "US": "usa;us;america;united states of america the", "KR": "korea;korea rep;korea republic of;republic of korea",
    "KP": "korea dem peoples rep;korea dem peoples republic of;korea democratic peoples republic of;dprk", "CD": "dr congo;drc;congo dem rep;congo kinshasa;democratic republic of congo;congo democratic republic of the",
    "CG": "congo rep;congo brazzaville;republic of congo", "CI": "cote divoire", "CZ": "czech republic;czechia", "MM": "burma", "NL": "holland;the netherlands", "AE": "uae;emirates",
    "MK": "macedonia;north macedonia;fyrom", "SZ": "swaziland", "TR": "turkey;turkiye", "VA": "vatican city;holy see", "RU": "russian federation", "IR": "iran islamic rep;iran islamic republic of",
    "SY": "syrian arab republic", "VE": "venezuela rb;venezuela bolivarian republic of", "BO": "bolivia plurinational state of", "TZ": "tanzania united republic of", "LA": "lao pdr;lao peoples democratic republic",
    "VN": "viet nam", "EG": "egypt arab rep", "YE": "yemen rep", "GM": "gambia the", "BS": "bahamas the", "SK": "slovak republic", "KG": "kyrgyz republic", "CV": "cape verde", "TL": "east timor",
    "MD": "moldova republic of", "BN": "brunei darussalam", "HK": "hong kong sar china", "MO": "macao sar china;macau", "PS": "west bank and gaza;palestinian territories;state of palestine",
    "FM": "micronesia fed sts;micronesia federated states of", "LC": "st lucia", "KN": "st kitts and nevis", "VC": "st vincent and the grenadines", "ST": "sao tome and principe", "TW": "taiwan province of china"}


def plain(name):
    """Without accents, signs and capitals, so that Côte d’Ivoire and COTE D'IVOIRE are the same."""
    name = unicodedata.normalize("NFKD", re.sub(r"['’`´.]", "", name.replace("ı", "i")).casefold())
    name = "".join(letter for letter in name if unicodedata.category(letter)[0] != "M" or "\u0900" <= letter <= "\u0dff")
    return " ".join(re.sub(r"[^\w\u0900-\u0dff]+", " ", name.replace("&", " and ")).split())


class Place:
    def __init__(self, feature, state):
        about = feature["properties"]
        self.state = state
        self.name = about["name"] if state else about["NAME_EN"] or about["NAME"]
        self.code = about["iso_3166_2"] if state else about["ISO_A2_EH"]
        self.country = about["iso_a2"] if state else self.code
        self.continent = "" if state else about["CONTINENT"]
        self.label = (about["longitude"], about["latitude"]) if state else (about["LABEL_X"], about["LABEL_Y"])
        shape = feature["geometry"]
        self.polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        # Best names first: a name of one place is not taken by another language's name for the next.
        if state:
            self.names = [[about["name"], about["iso_3166_2"]], [about["postal"]], [about["name_en"] or "", about["name_alt"] or ""]]
        else:
            self.names = [[about["NAME"], about["NAME_LONG"], about["NAME_EN"], about["ADMIN"], about["FORMAL_EN"] or ""], [about["ISO_A2"], about["ISO_A3"]],
                          [about["ISO_A2_EH"], about["ISO_A3_EH"], *ALSO.get(self.code, "").split(";")]]
        other = "name_" if state else "NAME_"
        self.names.append([value for key, value in about.items() if key.startswith(other) and len(key) in (7, 8) and isinstance(value, str)])


def _load(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "map", name + ".geojson")
    if not os.path.isfile(path):
        raise Stop("provider.missing-map", "the shapes of the map are not downloaded yet", "run: bin/cw add natural-earth")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["features"]


@functools.lru_cache
def countries():
    return [Place(feature, False) for feature in _load("ne_50m_admin_0_countries")]


@functools.lru_cache
def states():
    return [Place(feature, True) for feature in _load("ne_50m_admin_1_states_provinces")]


def directory(places):
    """{plain name: place}. A name that two places have on the same level belongs to nobody."""
    found = {}
    for level in range(4):
        fresh = {}
        for place in places:
            for names in place.names[level]:
                for name in (names or "").split("|"):
                    key = plain(name)
                    if key and key != "99" and key not in found:
                        fresh.setdefault(key, set()).add(place)
        found.update({key: owners.pop() for key, owners in fresh.items() if len(owners) == 1})
    return found


def near(name, names):
    """Names that look like this one, for the message about an unknown name."""
    close = difflib.get_close_matches(plain(name), names, 1, 0.75)
    return names[close[0]].name if close else ""
