"""Inspect OpenType GPOS pair-positioning and legacy kern tables in a font."""
import json
import os
import re
import statistics

from fontTools.ttLib import TTFont

COMMON_LATIN_PAIRS = (
    "AV", "VA", "AW", "WA", "AT", "TA", "AY", "YA",
    "To", "Te", "Tr", "Ta", "Tu", "Ty", "We", "Wo",
    "Wa", "LT", "LV", "LW", "LY", "Va", "Ve", "Vo",
    "Yo", "Ya", "Ye", "FA", "PA", "RT", "rv", "ox",
)

MAX_EXPANDED_PAIRS = 250_000


def _name(font, name_id):
    table = font.get("name")
    return table.getDebugName(name_id) if table else None


def _characters(font):
    cmap = font.getBestCmap()
    if cmap:
        return cmap
    if "cmap" not in font:
        return {}
    sym = font["cmap"].getcmap(3, 0)
    if not sym:
        return {}
    letters = {code - 0xF000: name for code, name in sym.cmap.items() if 0xF020 <= code <= 0xF0FF}
    return {**letters, **sym.cmap}


def _reverse_cmap(cmap):
    """Map each glyph name to a canonical character, preferring printable ASCII."""
    rev = {}
    for codepoint in sorted(cmap.keys()):
        gname = cmap[codepoint]
        ch = chr(codepoint)
        if gname not in rev:
            rev[gname] = ch
        else:
            prev = ord(rev[gname])
            if not (0x20 <= prev <= 0x7E) and (0x20 <= codepoint <= 0x7E):
                rev[gname] = ch
    return rev


def _lang_systems(script):
    systems = []
    if script.DefaultLangSys is not None:
        systems.append(("dflt", script.DefaultLangSys))
    for rec in getattr(script, "LangSysRecord", None) or []:
        systems.append((rec.LangSysTag.strip(), rec.LangSys))
    return systems


def _value_adjustment(val1, val2, vertical=False):
    """Extract the effective kerning adjustment from a PairPos ValueRecord pair."""
    if vertical:
        adv = (getattr(val1, "YAdvance", 0) or 0) + (getattr(val2, "YAdvance", 0) or 0)
        if adv:
            return int(adv)
        return int((getattr(val1, "YPlacement", 0) or 0) + (getattr(val2, "YPlacement", 0) or 0))
    adv = (getattr(val1, "XAdvance", 0) or 0) + (getattr(val2, "XAdvance", 0) or 0)
    if adv:
        return int(adv)
    return int((getattr(val1, "XPlacement", 0) or 0) + (getattr(val2, "XPlacement", 0) or 0))


def _feature_tags_for_direction(direction):
    if direction == "vertical":
        return {"vkrn"}
    if direction == "both":
        return {"kern", "vkrn"}
    return {"kern"}


def _inspect_gpos(font, direction, script_filter):
    info = {
        "present": "GPOS" in font,
        "features_found": [],
        "script_coverage": [],
        "lookup_count": 0,
        "format1_subtables": 0,
        "format2_subtables": 0,
        "format1_pairs": 0,
        "format2_class_pairs": 0,
        "format2_expanded_pairs": 0,
        "pair_count": 0,
        "truncated": False,
        "estimated_total_pairs": 0,
        "script_matched": True,
    }
    if "GPOS" not in font:
        return {}, info

    gpos = font["GPOS"].table
    if not (gpos and gpos.FeatureList and gpos.LookupList):
        return {}, info

    wanted_tags = _feature_tags_for_direction(direction)
    features = gpos.FeatureList.FeatureRecord or []
    lookups = gpos.LookupList.Lookup or []

    feature_meta = {}
    found_tags = set()
    for idx, rec in enumerate(features):
        tag = rec.FeatureTag.strip()
        if tag in wanted_tags:
            found_tags.add(tag)
            lookup_indices = [
                li for li in (rec.Feature.LookupListIndex or [])
                if 0 <= li < len(lookups)
            ]
            feature_meta[idx] = (tag, lookup_indices)

    info["features_found"] = sorted(found_tags)

    # Walk ScriptList to map script/language coverage of kern/vkrn features.
    coverage_by_script = {}
    selected_lookups = []
    seen_lookup_keys = set()
    filter_norm = script_filter.strip()
    matched_script = not filter_norm

    if gpos.ScriptList and gpos.ScriptList.ScriptRecord:
        for srec in gpos.ScriptList.ScriptRecord:
            stag = srec.ScriptTag.strip()
            langs = []
            stags = set()
            slookups = set()
            for ltag, lsys in _lang_systems(srec.Script):
                f_indices = list(getattr(lsys, "FeatureIndex", None) or [])
                req = getattr(lsys, "ReqFeatureIndex", 0xFFFF)
                if req != 0xFFFF:
                    f_indices.append(req)
                matched_here = False
                for fi in f_indices:
                    if fi in feature_meta:
                        ftag, l_list = feature_meta[fi]
                        matched_here = True
                        stags.add(ftag)
                        for li in l_list:
                            slookups.add((li, ftag == "vkrn"))
                if matched_here and ltag not in langs:
                    langs.append(ltag)
            if langs:
                coverage_by_script[stag] = {
                    "script": stag,
                    "languages": sorted(langs),
                    "features": sorted(stags),
                    "lookup_count": len({li for li, _ in slookups}),
                }
                if not filter_norm or stag == filter_norm:
                    if filter_norm and stag == filter_norm:
                        matched_script = True
                    for key in sorted(slookups):
                        if key not in seen_lookup_keys:
                            seen_lookup_keys.add(key)
                            selected_lookups.append(key)

    info["script_coverage"] = [coverage_by_script[k] for k in sorted(coverage_by_script)]
    info["script_matched"] = matched_script

    # Fallback: if no ScriptList matched and no script filter was set, collect directly from FeatureList.
    if not selected_lookups and not filter_norm:
        for _fi, (ftag, l_list) in sorted(feature_meta.items()):
            for li in l_list:
                key = (li, ftag == "vkrn")
                if key not in seen_lookup_keys:
                    seen_lookup_keys.add(key)
                    selected_lookups.append(key)

    info["lookup_count"] = len(selected_lookups)
    glyph_order = font.getGlyphOrder()
    totals = {}
    estimated = 0

    for lookup_idx, is_vertical in selected_lookups:
        lookup = lookups[lookup_idx]
        axis = "vertical" if is_vertical else "horizontal"
        # Within a single GPOS lookup, the first matching record wins, even if zero.
        lookup_pairs = {}
        earlier_classes = []

        def class_matched(g1, g2):
            for covered, cm1, cm2, lengths in earlier_classes:
                if g1 in covered:
                    i = cm1.get(g1, 0)
                    j = cm2.get(g2, 0)
                    if 0 <= i < len(lengths) and 0 <= j < lengths[i]:
                        return True
            return False

        for raw_st in lookup.SubTable or []:
            st = getattr(raw_st, "ExtSubTable", raw_st)
            if getattr(st, "LookupType", None) != 2 and type(st).__name__ != "PairPos":
                continue
            fmt = getattr(st, "Format", None)
            if fmt == 1:
                info["format1_subtables"] += 1
                cov_glyphs = getattr(getattr(st, "Coverage", None), "glyphs", None) or []
                pair_sets = getattr(st, "PairSet", None) or []
                for first_glyph, pair_set in zip(cov_glyphs, pair_sets):
                    for pvr in getattr(pair_set, "PairValueRecord", None) or []:
                        val = _value_adjustment(
                            getattr(pvr, "Value1", None),
                            getattr(pvr, "Value2", None),
                            vertical=is_vertical,
                        )
                        pair = (first_glyph, pvr.SecondGlyph, axis)
                        if val != 0:
                            info["format1_pairs"] += 1
                        matched_before = pair in lookup_pairs or (
                            earlier_classes and class_matched(first_glyph, pvr.SecondGlyph)
                        )
                        if not matched_before:
                            lookup_pairs[pair] = val
                            if val != 0:
                                estimated += 1
            elif fmt == 2:
                info["format2_subtables"] += 1
                cov_glyphs = getattr(getattr(st, "Coverage", None), "glyphs", None) or []
                c1_map = getattr(getattr(st, "ClassDef1", None), "classDefs", None) or {}
                c2_map = getattr(getattr(st, "ClassDef2", None), "classDefs", None) or {}
                class1_glyphs = {}
                for g in cov_glyphs:
                    class1_glyphs.setdefault(c1_map.get(g, 0), []).append(g)
                class2_glyphs = {}
                for g in glyph_order:
                    class2_glyphs.setdefault(c2_map.get(g, 0), []).append(g)

                for c1_idx, c1_rec in enumerate(getattr(st, "Class1Record", None) or []):
                    g1_list = class1_glyphs.get(c1_idx)
                    if not g1_list:
                        continue
                    for c2_idx, c2_rec in enumerate(getattr(c1_rec, "Class2Record", None) or []):
                        val = _value_adjustment(
                            getattr(c2_rec, "Value1", None),
                            getattr(c2_rec, "Value2", None),
                            vertical=is_vertical,
                        )
                        if val == 0:
                            continue
                        g2_list = class2_glyphs.get(c2_idx)
                        if not g2_list:
                            continue
                        info["format2_class_pairs"] += 1
                        cell_size = len(g1_list) * len(g2_list)
                        estimated += cell_size
                        if info["truncated"]:
                            continue
                        if len(totals) + len(lookup_pairs) + cell_size > MAX_EXPANDED_PAIRS:
                            info["truncated"] = True
                            continue
                        for g1 in g1_list:
                            for g2 in g2_list:
                                pair = (g1, g2, axis)
                                if pair not in lookup_pairs and not (earlier_classes and class_matched(g1, g2)):
                                    lookup_pairs[pair] = val
                                    info["format2_expanded_pairs"] += 1

                # A covered first glyph matches a class subtable for every valid
                # class combination, including cells whose adjustment is zero.
                # Keep this compact instead of expanding all zero-valued pairs.
                earlier_classes.append((
                    set(cov_glyphs), c1_map, c2_map,
                    [len(getattr(rec, "Class2Record", None) or [])
                     for rec in (getattr(st, "Class1Record", None) or [])],
                ))

        # Across separate lookups, OpenType positioning values accumulate.
        for pair, val in lookup_pairs.items():
            if val == 0:
                continue
            combined = totals.get(pair, 0) + val
            if combined == 0:
                totals.pop(pair, None)
            else:
                totals[pair] = combined

    info["pair_count"] = len(totals)
    info["estimated_total_pairs"] = max(estimated, len(totals))
    return totals, info


def _inspect_legacy_kern(font, direction):
    info = {
        "present": "kern" in font,
        "subtable_count": 0,
        "formats": [],
        "pair_count": 0,
    }
    if "kern" not in font:
        return {}, info

    known = set(font.getGlyphOrder())
    pairs = {}
    formats = set()
    for st in getattr(font["kern"], "kernTables", None) or []:
        info["subtable_count"] += 1
        fmt = getattr(st, "format", None)
        if fmt is not None:
            formats.add(int(fmt))
        kt = getattr(st, "kernTable", None)
        if not kt:
            continue
        cov = getattr(st, "coverage", 1)
        is_horizontal = bool(cov & 0x01)
        is_minimum = bool(cov & 0x02)
        is_cross_stream = bool(cov & 0x04)
        is_override = bool(cov & 0x08)
        if is_minimum or is_cross_stream:
            continue
        if direction == "horizontal" and not is_horizontal:
            continue
        if direction == "vertical" and is_horizontal:
            continue
        axis = "horizontal" if is_horizontal else "vertical"
        for glyphs, val in kt.items():
            if (not val and not is_override) or not known.issuperset(glyphs):
                continue
            pair = (glyphs[0], glyphs[1], axis)
            val_int = int(val or 0)
            if is_override:
                if val_int:
                    pairs[pair] = val_int
                else:
                    pairs.pop(pair, None)
            else:
                combined = pairs.get(pair, 0) + val_int
                if combined == 0:
                    pairs.pop(pair, None)
                else:
                    pairs[pair] = combined

    info["formats"] = sorted(formats)
    info["pair_count"] = len(pairs)
    return pairs, info


def _parse_audit_pairs(raw):
    text = str(raw or "").strip()
    if not text:
        return list(COMMON_LATIN_PAIRS)
    tokens = [tok for tok in re.split(r"[\s,;]+", text) if tok]
    if not tokens:
        return list(COMMON_LATIN_PAIRS)
    bad = [tok for tok in tokens if len(tok) != 2]
    if bad:
        raise ValueError(
            f"audit_pairs must be two-character pairs separated by spaces or commas, got {bad[0]!r}"
        )
    return list(dict.fromkeys(tokens))


def _format_pair_entry(pair, value, upm, rev_cmap):
    left, right, axis = pair
    ch1 = rev_cmap.get(left)
    ch2 = rev_cmap.get(right)
    entry = {
        "left_glyph": left,
        "right_glyph": right,
        "direction": axis,
        "pair_text": f"{ch1}{ch2}" if (ch1 is not None and ch2 is not None) else None,
        "value": value,
        "em_percent": round((value / upm) * 100.0, 2) if upm else 0.0,
    }
    return entry


def _stats(pairs, upm):
    values = list(pairs.values())
    return {
        "pair_count": len(pairs),
        "negative_pair_count": sum(1 for v in values if v < 0),
        "positive_pair_count": sum(1 for v in values if v > 0),
        "min_adjustment": min(values) if values else 0,
        "max_adjustment": max(values) if values else 0,
        "min_em_percent": round((min(values) / upm) * 100.0, 2) if (values and upm) else 0.0,
        "max_em_percent": round((max(values) / upm) * 100.0, 2) if (values and upm) else 0.0,
        "mean_adjustment": round(statistics.fmean(values), 2) if values else 0.0,
        "median_adjustment": round(statistics.median(values), 2) if values else 0.0,
        "mean_abs_adjustment": round(statistics.fmean(abs(v) for v in values), 2) if values else 0.0,
    }


def inspect(inp, s, out_dir):
    top_pairs = int(s.get("top_pairs", 20))
    if top_pairs < 0 or top_pairs > 500:
        raise ValueError(f"top_pairs must be between 0 and 500, got {top_pairs}")
    direction = str(s.get("direction", "horizontal")).strip().lower()
    if direction not in ("horizontal", "vertical", "both"):
        raise ValueError(f"direction must be horizontal, vertical, or both, got {direction!r}")
    script_filter = str(s.get("script", "") or "").strip()
    if len(script_filter) > 4:
        raise ValueError(f"script must be a 1-4 character OpenType tag such as 'latn' or 'DFLT', got {script_filter!r}")
    include_all = bool(s.get("include_all_pairs", False))
    audit_list = _parse_audit_pairs(s.get("audit_pairs", ""))

    with TTFont(inp, recalcTimestamp=False) as font:
        upm = int(font["head"].unitsPerEm) if "head" in font else 1000
        family = _name(font, 16) or _name(font, 1)
        style = _name(font, 17) or _name(font, 2)
        flavor = font.flavor or ("otf" if ("CFF " in font or "CFF2" in font) else "ttf")
        is_cff = "CFF " in font or "CFF2" in font
        glyph_count = len(font.getGlyphOrder())
        cmap = _characters(font)
        rev_cmap = _reverse_cmap(cmap)

        gpos_pairs, gpos_info = _inspect_gpos(font, direction, script_filter)
        legacy_pairs, legacy_info = _inspect_legacy_kern(font, direction)

    if gpos_pairs:
        effective_source = "gpos"
        effective_pairs = gpos_pairs
    elif legacy_pairs and not script_filter:
        effective_source = "kern"
        effective_pairs = legacy_pairs
    else:
        effective_source = "none"
        effective_pairs = {}

    has_kerning = len(effective_pairs) > 0
    values = list(effective_pairs.values())
    neg_items = sorted(((p, v) for p, v in effective_pairs.items() if v < 0), key=lambda item: (item[1], item[0]))
    pos_items = sorted(((p, v) for p, v in effective_pairs.items() if v > 0), key=lambda item: (-item[1], item[0]))

    # Count each glyph pair and direction independently; never combine the axes.
    stats = _stats(effective_pairs, upm)
    directions = ("horizontal", "vertical") if direction == "both" else (direction,)
    summary_by_direction = {
        axis: _stats({p: v for p, v in effective_pairs.items() if p[2] == axis}, upm)
        for axis in directions
    }

    tightest = [_format_pair_entry(p, v, upm, rev_cmap) for p, v in neg_items[:top_pairs]]
    widest = [_format_pair_entry(p, v, upm, rev_cmap) for p, v in pos_items[:top_pairs]]

    audit_results = []
    supported_count = 0
    kerned_count = 0
    for token in audit_list:
        c1, c2 = token[0], token[1]
        g1 = cmap.get(ord(c1))
        g2 = cmap.get(ord(c2))
        supported = g1 is not None and g2 is not None
        if supported:
            supported_count += 1
            if any(effective_pairs.get((g1, g2, axis), 0) != 0 for axis in directions):
                kerned_count += 1
        for axis in directions:
            val = effective_pairs.get((g1, g2, axis), 0) if supported else 0
            audit_results.append({
                "pair": token,
                "left_glyph": g1,
                "right_glyph": g2,
                "direction": axis,
                "supported": supported,
                "kerned": bool(supported and val != 0),
                "value": val,
                "em_percent": round((val / upm) * 100.0, 2) if upm else 0.0,
            })

    audit_summary = {
        "checked": len(audit_list),
        "supported": supported_count,
        "kerned": kerned_count,
        "unkerned": supported_count - kerned_count,
        "missing_glyphs": len(audit_list) - supported_count,
        "coverage_percent": round((kerned_count / supported_count) * 100.0, 1) if supported_count else 0.0,
    }

    warnings = []
    if script_filter and not gpos_info["script_matched"]:
        warnings.append(f"Script tag {script_filter!r} has no kerning lookups in GPOS")
    if not has_kerning and not (script_filter and not gpos_info["script_matched"]):
        warnings.append("Font has no kerning pairs for the requested direction")
    if effective_source == "kern":
        msg = "Font uses only a legacy kern table without OpenType GPOS kerning"
        if is_cff:
            msg += "; many OpenType renderers ignore legacy kern tables in CFF/OTF fonts"
        warnings.append(msg)
    if gpos_info["pair_count"] > 0 and legacy_info["pair_count"] > 0:
        if gpos_info["pair_count"] != legacy_info["pair_count"]:
            warnings.append(
                f"Both GPOS ({gpos_info['pair_count']} pairs) and legacy kern ({legacy_info['pair_count']} pairs) "
                "are present with different pair counts; modern shapers use GPOS"
            )
    if gpos_info["truncated"]:
        warnings.append(
            f"GPOS class kerning exceeded {MAX_EXPANDED_PAIRS} pairs (estimated {gpos_info['estimated_total_pairs']}); "
            "pair list was capped for memory safety"
        )
    if values and upm and max(abs(min(values)), abs(max(values))) > upm * 0.5:
        warnings.append("Extreme kerning adjustment exceeds 50% of units_per_em")

    report = {
        "font": {
            "family": family,
            "style": style,
            "flavor": flavor,
            "units_per_em": upm,
            "glyph_count": glyph_count,
        },
        "direction": direction,
        "script_filter": script_filter or None,
        "has_kerning": has_kerning,
        "effective_source": effective_source,
        "tables": {
            "gpos": gpos_info,
            "legacy_kern": legacy_info,
        },
        "summary": stats,
        "summary_by_direction": summary_by_direction,
        "tightest_pairs": tightest,
        "widest_pairs": widest,
        "common_pair_audit": {
            "summary": audit_summary,
            "pairs": audit_results,
        },
        "warnings": warnings,
    }

    if include_all:
        all_sorted = sorted(effective_pairs.items(), key=lambda item: item[0])
        report["pairs"] = [_format_pair_entry(p, v, upm, rev_cmap) for p, v in all_sorted]

    out = os.path.join(out_dir, "kerning.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return {"kerning": {
        "path": out,
        "format": "json",
        "props": {
            "has_kerning": has_kerning,
            "effective_source": effective_source,
            "pair_count": stats["pair_count"],
            "gpos_pair_count": gpos_info["pair_count"],
            "legacy_kern_pair_count": legacy_info["pair_count"],
            "audit_kerned": audit_summary["kerned"],
            "audit_supported": audit_summary["supported"],
        },
    }}
