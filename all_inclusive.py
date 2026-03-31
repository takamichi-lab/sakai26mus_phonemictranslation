#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
sound_score.py

all_inclusive.ipynb / sound_score.py の処理を整理し直して、

- 中間ファイルを書き出さず、すべてメモリ上で完結
- 入力: jp.txt, en.txt, lyrics_template.csv
- 出力: 各行ごとの「発音類似度スコア」と、その平均

を計算するスクリプトです。

使い方:
    python sound_score.py jp.txt en.txt yasasiisuiseiref_lyrics_template.csv
"""

from __future__ import annotations

import sys
import csv
import json
import re
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

# ---------------------------
# 外部ライブラリ
# ---------------------------

import pyopenjtalk  # JP -> phoneme

# CMUdict (英語 -> ARPAbet)
try:
    import cmudict as _cmd
    _CMU_DICT = _cmd.dict()
except Exception:
    # cmudict(pip) が無い場合は NLTK から
    import nltk
    from nltk.corpus import cmudict
    nltk.download("cmudict", quiet=True)
    _CMU_DICT = cmudict.dict()

# pyphen（あれば使う）
try:
    import pyphen
    _pyphen_dic = pyphen.Pyphen(lang="en_US")
except Exception:
    _pyphen_dic = None


# ============================================================
# 1. 英語テキスト -> ARPAbet / シラブル
# ============================================================

def clean_en_line(line: str) -> str:
    """英語行の簡易クリーニング"""
    line = (line or "").replace("’", "'")
    line = re.sub(r"[^A-Za-z' ]+", " ", line)
    line = " ".join(w for w in line.split() if w)
    return line


def en_line_to_phonemes(en_line: str) -> str:
    """
    英語1行を CMUdict で ARPAbet列に変換し、スペース区切りの文字列にする。
    例: "We now" -> "W IY1 N AW1"
    """
    line = clean_en_line(en_line or "")
    if not line:
        return ""
    phones: List[str] = []
    for w in line.split():
        key = w.lower()
        if key in _CMU_DICT:
            phones.extend(_CMU_DICT[key][0])  # 最初の発音を採用
        else:
            # 未登録語は無視（発音類似度には寄与しない）
            continue
    return " ".join(phones)


def english_text_to_syllables(text: str) -> str:
    """
    英語テキストを語単位でシラブル分割し、語内は '-'、語間はスペースで結合。
    例: "hello world" -> "hel-lo world"（pyphen があればより良い結果）
    """
    if not text:
        return ""
    words = text.strip().split()
    syl_words = []
    _vowel_re = re.compile(r"[aeiouyAEIOUY]+")

    def _fallback_split_en_word(word: str) -> List[str]:
        if not word:
            return []
        if not re.search(r"[A-Za-z]", word):
            return [word]
        parts = []
        i = 0
        while i < len(word):
            m = _vowel_re.search(word, i)
            if not m:
                parts.append(word[i:])
                break
            start, end = m.span()
            onset = word[i:start] if start > i else ""
            nucleus = word[start:end]
            j = end
            while j < len(word) and not _vowel_re.match(word[j]):
                j += 1
            parts.append(onset + nucleus + word[end:j])
            i = j
        parts = [p for p in parts if p]
        return parts if parts else [word]

    for w in words:
        if _pyphen_dic is not None:
            syl = _pyphen_dic.inserted(w)
            syl_words.append(syl if syl else w)
        else:
            syls = _fallback_split_en_word(w)
            syl_words.append("-".join(syls))
    return " ".join(syl_words)


# ============================================================
# 2. 日本語（ひらがな） -> モーラ & phoneme
# ============================================================

SMALL = set(list("ゃゅょぁぃぅぇぉゎ"))


def jp_line_to_phonemes(hira_line: str) -> str:
    """ひらがな1行を pyopenjtalk.g2p で phoneme 列へ"""
    text = (hira_line or "").strip()
    if not text:
        return ""
    return pyopenjtalk.g2p(text)  # "k o N n i ch i w a" など


def split_mora(hira: str) -> List[str]:
    """
    見た目のモーラ分割。
    小書きゃゅょぁぃぅぇぉゎは直前と結合、'っ' は独立。
    """
    out = []
    prev = ""
    for ch in hira:
        if ch == "っ":
            if prev:
                out.append(prev)
                prev = ""
            out.append("っ")
            continue
        if ch in SMALL:
            prev += ch
            out.append(prev)
            prev = ""
            continue
        if prev:
            out.append(prev)
            prev = ""
        prev = ch
    if prev:
        out.append(prev)
    return out


JP_VOWELS = {"a", "i", "u", "e", "o"}


def assign_jp_phones_per_mora(moras: List[str], phone_seq: List[str]) -> List[List[str]]:
    """
    jtalk の phoneme 列を、モーラごとに左から貪欲に配分。
    1モーラあたり最低1トークン割り当て。
    """
    rem = phone_seq[:]
    boxes: List[List[str]] = []
    for m in moras:
        cur: List[str] = []
        if m == "っ":
            if rem:
                cur.append(rem.pop(0))
            boxes.append(cur)
            continue
        if m == "ん":
            if rem:
                cur.append(rem.pop(0))
            boxes.append(cur)
            continue

        took_vowel = False
        while rem:
            t = rem.pop(0)
            cur.append(t)
            if t in JP_VOWELS:
                took_vowel = True
                break
        if not took_vowel and not cur and rem:
            cur.append(rem.pop(0))
        boxes.append(cur)
    if rem:
        boxes[-1].extend(rem)
    return boxes


# ============================================================
# 3. EN: syllable text <-> ARPAbet の割り当て
# ============================================================

def en_syllables_to_string(en_syls: str) -> str:
    """
    notebook で使っていた「シラブル文字列の微調整版」。
    CMUdict から再度音素を見て、ハイフン位置をちょっと修正。
    """
    VOWELS_BASE = {
        "AA", "AE", "AH", "AO", "AW", "AY",
        "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    }

    def split_word_by_phoneme_syllables(word: str) -> List[str]:
        word_clean = re.sub(r"[,.]", "", word.lower())
        if word_clean not in _CMU_DICT:
            return [word]
        phs = _CMU_DICT[word_clean][0]
        vowel_re = re.compile(r"^[AEIOU][A-Z]*[0-2]$")
        vowel_indices = [i for i, p in enumerate(phs) if vowel_re.match(p)]
        if len(vowel_indices) < 2:
            return [word]
        splits = []
        for i in range(1, len(vowel_indices)):
            if vowel_indices[i] == vowel_indices[i - 1] + 1:
                splits.append(vowel_indices[i])
        chars = list(word_clean)
        n = len(chars)
        boundaries = [0]
        for idx in splits:
            boundaries.append(round(idx / len(phs) * n))
        boundaries.append(n)
        result = []
        for i in range(1, len(boundaries)):
            result.append("".join(chars[boundaries[i - 1]:boundaries[i]]))
        if len(result) == 1 and len(vowel_indices) > 1:
            seg_len = n // len(vowel_indices)
            result = [word_clean[i * seg_len:(i + 1) * seg_len]
                      for i in range(len(vowel_indices))]
            if sum(len(r) for r in result) < n:
                result[-1] += word_clean[len(result) * seg_len:]
        orig = re.sub(r"[,.]", "", word)
        if len(result) == 1:
            return [word]
        if sum(len(r) for r in result) != len(orig):
            return ["-".join(result)]
        segs = []
        idx = 0
        for r in result:
            segs.append(orig[idx:idx + len(r)])
            idx += len(r)
        return ["-".join(segs)]

    words = []
    for word in en_syls.split():
        if "-" in word:
            subwords = word.split("-")
            joined = "-".join(split_word_by_phoneme_syllables(sw)[0] for sw in subwords)
            words.append(joined)
        else:
            split = split_word_by_phoneme_syllables(word)
            words.append(split[0] if split else word)
    return " ".join(words)


def assign_en_arpabet_per_syllable_from_inputs(
    en: str, en_ph: str, new_en_syls: str
) -> Tuple[List[str], List[List[str]]]:
    """
    入力:
      - en          : 英文
      - en_ph       : 行全体の ARPAbet（空白区切り）
      - new_en_syls : 単語は空白区切り、音節は '-' 区切り（例: "in-to the qui-et-ness"）

    出力:
      - syls_display : 文字側の音節列（小文字化・[, .]除去）
      - en_ph_boxes  : syls_display と同じ長さの配列。各要素は音節に対応する ARPAbet の配列
    """

    VOWELS_BASE = {
        "AA", "AE", "AH", "AO", "AW", "AY",
        "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    }
    SYLLABIC_NUCLEI = {"ER", "EL", "EM", "EN", "ENG", "AXR"}
    ALLOWED_ONSETS = {
        ("P",), ("B",), ("T",), ("D",), ("K",), ("G",),
        ("F",), ("V",), ("TH",), ("DH",), ("S",), ("Z",), ("SH",), ("ZH",), ("HH",),
        ("CH",), ("JH",),
        ("M",), ("N",), ("NG",), ("L",), ("R",), ("W",), ("Y",),
        ("P", "R"), ("B", "R"), ("T", "R"), ("D", "R"), ("K", "R"), ("G", "R"),
        ("F", "R"), ("TH", "R"), ("SH", "R"),
        ("P", "L"), ("B", "L"), ("K", "L"), ("G", "L"), ("F", "L"), ("TH", "L"), ("S", "L"),
        ("K", "W"), ("G", "W"), ("T", "W"), ("D", "W"), ("S", "W"),
        ("S", "P"), ("S", "T"), ("S", "K"), ("S", "F"), ("S", "TH"),
        ("S", "P", "R"), ("S", "P", "L"),
        ("S", "T", "R"), ("S", "T", "L"),
        ("S", "K", "R"), ("S", "K", "L"), ("S", "K", "W"),
    }
    S_OBSTRUENT = {"S"}

    def _strip_stress(p: str) -> str:
        return re.sub(r"\d$", "", p)

    def _is_vowel(p: str) -> bool:
        return _strip_stress(p) in VOWELS_BASE

    def _starts_with_vowel_text(s: str) -> bool:
        return bool(s) and s[0].lower() in "aeiouy"

    def _normalize_word_text(w: str) -> str:
        return re.sub(r"[,.]", "", w.lower())

    def _syllabify_with_text_guidance(phones: List[str], text_syllables: List[str]) -> List[List[str]]:
        if not phones:
            return [[] for _ in range(max(1, len(text_syllables)))]
        nuclei = [i for i, p in enumerate(phones) if _is_vowel(p)]
        if not nuclei:
            if not text_syllables:
                return [phones[:]]
            out_ = [[] for _ in text_syllables]
            out_[0] = phones[:]
            return out_

        S = len(nuclei)
        ts = list(text_syllables)
        if len(ts) < S:
            ts += [""] * (S - len(ts))
        elif len(ts) > S:
            ts = ts[:S - 1] + ["".join(ts[S - 1:])]

        syl = [{"on": [], "nu": [phones[nuclei[i]]], "co": []} for i in range(S)]
        syl[0]["on"].extend(phones[:nuclei[0]])

        for i in range(S - 1):
            ln, rn = nuclei[i], nuclei[i + 1]
            inter_full = phones[ln + 1:rn]
            if not inter_full:
                continue
            next_text = ts[i + 1]
            next_nucleus_base = _strip_stress(phones[rn])
            inter_base = [_strip_stress(p) for p in inter_full]

            if next_nucleus_base in SYLLABIC_NUCLEI:
                syl[i]["co"].extend(inter_full)
                continue

            if _starts_with_vowel_text(next_text):
                syl[i]["co"].extend(inter_full)
                continue

            if len(inter_base) >= 2 and inter_base[0] in S_OBSTRUENT:
                rest = inter_base[1:]
                best = 0
                for L in (3, 2, 1):
                    if len(rest) >= L and tuple(rest[:L]) in ALLOWED_ONSETS:
                        best = L
                        break
                if best > 0:
                    syl[i]["co"].append(inter_full[0])
                    syl[i + 1]["on"].extend(inter_full[1:1 + best])
                    leftover = inter_full[1 + best:]
                    if leftover:
                        syl[i]["co"].extend(leftover)
                    continue

            best = 0
            for L in (3, 2, 1):
                if len(inter_base) >= L and tuple(inter_base[-L:]) in ALLOWED_ONSETS:
                    best = L
                    break
            if best == 0:
                best = 1

            coda = inter_full[:-best]
            onset = inter_full[-best:]
            syl[i]["co"].extend(coda)
            syl[i + 1]["on"].extend(onset)

        syl[-1]["co"].extend(phones[nuclei[-1] + 1:])
        return [s["on"] + s["nu"] + s["co"] for s in syl]

    def _load_cmudict_getter():
        def _get(word: str):
            w = word.lower()
            return _CMU_DICT.get(w, [None])[0]
        return _get

    get_phones = _load_cmudict_getter()

    syls_display: List[str] = []
    per_word_parts: List[int] = []
    for w in new_en_syls.strip().split():
        parts = [p for p in w.split("-") if p]
        parts_norm = [_normalize_word_text(p) for p in parts] if parts else [_normalize_word_text(w)]
        if parts_norm == [""]:
            continue
        syls_display.extend(parts_norm)
        per_word_parts.append(len(parts_norm))

    words_for_lookup = [_normalize_word_text(w.replace("-", "")) for w in new_en_syls.strip().split()]
    ph_stream = [p for p in en_ph.split() if p]

    en_ph_boxes: List[List[str]] = []
    cursor_syl = 0
    for w_norm, parts_cnt in zip(words_for_lookup, per_word_parts):
        parts_for_word = syls_display[cursor_syl: cursor_syl + parts_cnt]
        cursor_syl += parts_cnt

        phones = get_phones(w_norm)

        def take_min_chunk_with_n_nuclei(stream: List[str], target: int):
            if target <= 0:
                return [], 0
            count = 0
            out_ = []
            used_ = 0
            for p in stream:
                out_.append(p)
                used_ += 1
                if _is_vowel(p):
                    count += 1
                    if count >= target:
                        break
            return out_, used_

        if phones and len(phones) > 0:
            if parts_cnt <= 1:
                word_boxes = [phones[:]]
            else:
                word_boxes = _syllabify_with_text_guidance(phones, parts_for_word)
        else:
            if parts_cnt <= 1:
                if ph_stream:
                    chunk, used = take_min_chunk_with_n_nuclei(ph_stream, 1)
                    if used == 0 and ph_stream:
                        chunk, used = [ph_stream[0]], 1
                    word_boxes = [chunk]
                    ph_stream = ph_stream[used:]
                else:
                    word_boxes = [[]]
            else:
                if ph_stream:
                    chunk, used = take_min_chunk_with_n_nuclei(ph_stream, parts_cnt)
                    if used == 0:
                        word_boxes = [[] for _ in range(parts_cnt)]
                    else:
                        word_boxes = _syllabify_with_text_guidance(chunk, parts_for_word)
                        ph_stream = ph_stream[used:]
                else:
                    word_boxes = [[] for _ in range(parts_cnt)]

        en_ph_boxes.extend(word_boxes)

    if len(en_ph_boxes) < len(syls_display):
        en_ph_boxes += [[] for _ in range(len(syls_display) - len(en_ph_boxes))]
    elif len(en_ph_boxes) > len(syls_display):
        en_ph_boxes = en_ph_boxes[:len(syls_display)]

    return syls_display, en_ph_boxes


# ============================================================
# 4. CSV（note）とのマッピング
# ============================================================

def load_csv_rows(csv_path: str) -> List[Dict[str, Any]]:
    """lyrics_template.csv を読み込み、index/kana_lyric/en_unit を整える"""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for r in rows:
        r["index"] = int(r["index"])
        r["kana_lyric"] = (r.get("kana_lyric") or "").strip()
        if "en_unit" not in r:
            r["en_unit"] = ""
    rows.sort(key=lambda r: r["index"])
    return rows


def split_hiragana_sequence(s: str) -> List[str]:
    return list(s or "")


def is_blank(kana: str) -> bool:
    return kana == ""


def is_long(kana: str) -> bool:
    return kana == "ー"


def absorb_trailing_longs(ptr: int, csv_rows: List[Dict[str, Any]], matched: List[int]) -> int:
    while ptr < len(csv_rows) and is_long(csv_rows[ptr]["kana_lyric"]):
        matched.append(csv_rows[ptr]["index"])
        ptr += 1
    return ptr


def map_one_line(
    jp_chars: List[str],
    csv_rows: List[Dict[str, Any]],
    start_ptr: int
) -> Tuple[List[int], int, List[str]]:
    """
    ひらがな1行を、csv_rows 上の kana_lyric に順にマッピングする。
    """
    i = 0
    ptr = start_ptr
    matched: List[int] = []
    warnings: List[str] = []

    while i < len(jp_chars):
        if ptr >= len(csv_rows):
            warnings.append("CSVが先に尽きました")
            break

        kana_csv = csv_rows[ptr]["kana_lyric"]

        if is_blank(kana_csv):
            ptr += 1
            continue

        if is_long(kana_csv):
            matched.append(csv_rows[ptr]["index"])
            ptr += 1
            continue

        L = len(kana_csv)
        next_segment = "".join(jp_chars[i:i + L])

        if L >= 2:
            if next_segment == kana_csv:
                matched.append(csv_rows[ptr]["index"])
                i += L
                ptr += 1
            else:
                warnings.append(
                    f"複数文字音符に不一致: csv='{kana_csv}' vs jp='{next_segment}'. 音符スキップ"
                )
                ptr += 1
        else:
            if i < len(jp_chars) and jp_chars[i] == kana_csv:
                matched.append(csv_rows[ptr]["index"])
                i += 1
                ptr += 1
            else:
                warnings.append(
                    f"1文字不一致: csv='{kana_csv}' vs jp='{jp_chars[i] if i < len(jp_chars) else ''}'. 音符スキップ"
                )
                ptr += 1

    if i >= len(jp_chars):
        ptr = absorb_trailing_longs(ptr, csv_rows, matched)

    return matched, ptr, warnings


def build_csv_lookup(rows: List[Dict[str, Any]]) -> Dict[int, str]:
    return {r["index"]: r["kana_lyric"] for r in rows}


def move_leading_longs_to_previous(
    assignments: List[List[int]], csv_lookup: Dict[int, str]
) -> None:
    """行頭が長音 'ー' の index を前の行へ移動"""
    for li in range(1, len(assignments)):
        while assignments[li]:
            first_idx = assignments[li][0]
            if is_long(csv_lookup.get(first_idx, "")):
                assignments[li - 1].append(first_idx)
                assignments[li].pop(0)
            else:
                break


# ============================================================
# 5. EN 音節を note へ割り当て
# ============================================================

VOWEL_SET = {
    "aa", "ae", "ax", "ah", "ao", "aw", "ay",
    "eh", "er", "ey",
    "ih", "iy",
    "ow", "oy",
    "uh", "uw",
}

def format_phoneme(p: str) -> str:
    return re.sub(r"[012]", "*", p.lower())


def ends_with_stressed_vowel(unit: Dict[str, Any]) -> bool:
    pho = unit.get("pho", {})
    if not pho:
        return False
    keys = sorted(pho.keys(), key=lambda x: int(x))
    last_p = format_phoneme(pho[keys[-1]])
    base = last_p.rstrip("*")
    return last_p.endswith("*") and (base in VOWEL_SET)


def unit_to_text_and_phones(unit: Dict[str, Any]) -> Tuple[str, List[str]]:
    syl = unit.get("syl", "")
    pho = unit.get("pho", {})
    all_phones = [format_phoneme(pho[k]) for k in sorted(pho.keys(), key=lambda x: int(x))]
    if unit.get("_stretch"):
        vowel_phones = [p for p in all_phones if p.rstrip("*") in VOWEL_SET]
        phones = vowel_phones or all_phones
    else:
        phones = all_phones
    return syl, phones


def combine_units(units: List[Dict[str, Any]]) -> str:
    if not units:
        return ""
    syls = []
    phones: List[str] = []
    for u in units:
        s, p = unit_to_text_and_phones(u)
        syls.append(s)
        phones.extend(p)
    syl_text = " ".join(syls).strip()
    if not syl_text and not phones:
        return ""
    return f"{syl_text} [{', '.join(phones)}]"


def assign_units_to_notes(
    note_indices: List[int], en_units: List[Dict[str, Any]]
) -> Dict[int, str]:
    """
    note_indices: この行の note index の並び
    en_units:     aligned_units 相当の英語音節ユニット
    戻り値: {index: "syl1 syl2 [p1, p2, ...]"} 形式
    """
    M = len(note_indices)
    K = len(en_units)
    result: Dict[int, str] = {}

    if M == 0:
        return result
    if K == 0:
        for idx in note_indices:
            result[idx] = ""
        return result

    if K == M:
        for idx, u in zip(note_indices, en_units):
            result[idx] = combine_units([u])
        return result

    if K > M:
        max_capacity = 2 * M
        used = en_units[:max_capacity]
        extra = len(used) - M
        base_slots = [1] * M
        if extra > 0:
            idxs = list(range(M))
            random.shuffle(idxs)
            for i in idxs[:extra]:
                base_slots[i] = 2
        p = 0
        for note_idx, slots in zip(note_indices, base_slots):
            group = used[p:p + slots]
            p += slots
            result[note_idx] = combine_units(group)
        return result

    # K < M
    R = M - K
    usage = [1] * K
    if M > 2 * K:
        # 一部音符は en_unit 空欄になる
        pass

    dup_needed = min(R, K)
    if dup_needed > 0:
        vowel_idxs = [i for i, u in enumerate(en_units) if ends_with_stressed_vowel(u)]
        other_idxs = [i for i in range(K) if i not in vowel_idxs]
        if len(vowel_idxs) >= dup_needed:
            candidates = vowel_idxs
        else:
            candidates = vowel_idxs + other_idxs
        random.shuffle(candidates)
        for i in candidates[:dup_needed]:
            usage[i] = 2

    expanded: List[Dict[str, Any]] = []
    for u, times in zip(en_units, usage):
        if times == 1:
            expanded.append(u)
        elif times == 2:
            expanded.append(u)
            u2 = dict(u)
            u2["_stretch"] = True
            expanded.append(u2)

    assigned_units = expanded[:M] + [None] * max(0, M - len(expanded))
    for idx, u in zip(note_indices, assigned_units):
        result[idx] = combine_units([u]) if u is not None else ""
    return result


# ============================================================
# 6. 最終スコアの計算
# ============================================================

mapping_dict = {
    "AA": {"a", "o"}, "AE": {"a", "e"}, "AH": {"a", "o"}, "AO": {"o"}, "AW": {"au", "a"},
    "AY": {"ae", "ai", "a", "i"}, "EH": {"a", "e"}, "ER": {"a"}, "EY": {"e", "i"},
    "IH": {"i", "e", "I"}, "IY": {"I"}, "OW": {"ou", "o", "u"}, "OY": {"oe", "oi", "o"},
    "UH": {"u", "o"}, "UW": {"u"},
    "B": {"b"}, "CH": {"ch", "t"}, "D": {"d"}, "DH": {"z"}, "F": {"h"}, "G": {"g"},
    "HH": {"h"}, "JH": {"Z"}, "K": {"k"}, "L": {"r"}, "M": {"m"}, "N": {"n"}, "NG": {"n"},
    "P": {"p"}, "R": {"r"}, "S": {"s", "sh"}, "SH": {"s", "sh"}, "T": {"t", "ts"},
    "TH": {"s"}, "V": {"b"}, "W": {"w"}, "Y": {"y"}, "Z": {"z"}, "ZH": {"z"}
}


def extract_en_phonemes(en_unit: str) -> List[str]:
    """
    en_unit: "we now [w, iy*, n, aw*]" のような文字列
    → 角括弧内だけ取り出して ARPAbet を大文字リストに
    """
    m = re.search(r"\[(.*?)\]", en_unit)
    if not m:
        return []
    phonemes = m.group(1).replace("*", "").replace(" ", "").split(",")
    return [p.upper() for p in phonemes if p]


def score_one_line(
    jp_text: str,
    csv_indices: List[int],
    note_dict: Dict[int, Dict[str, Any]]
) -> Tuple[float, int, int]:
    """
    1行（jp_text & note indices）に対してスコアを計算。
    戻り値: (score, match_count, max_match)
    """
    match_count = 0
    total_notes = 0

    for idx in csv_indices:
        note = note_dict.get(idx)
        if not note:
            continue
        kana = note["kana_lyric"]
        en_unit = note.get("en_unit", "")
        if not en_unit:
            continue

        jp_phonemes = jp_line_to_phonemes(kana).split()
        en_phonemes = extract_en_phonemes(en_unit)

        local_score = 0
        if len(jp_phonemes) >= 2 and len(en_phonemes) >= 2:
            if en_phonemes[0] in mapping_dict and jp_phonemes[0] in mapping_dict[en_phonemes[0]]:
                local_score += 1
            if en_phonemes[-1] in mapping_dict and jp_phonemes[-1] in mapping_dict[en_phonemes[-1]]:
                local_score += 1
        elif len(jp_phonemes) == 1 and len(en_phonemes) >= 1:
            if en_phonemes[0] in mapping_dict and jp_phonemes[0] in mapping_dict[en_phonemes[0]]:
                local_score += 1
            elif en_phonemes[-1] in mapping_dict and jp_phonemes[0] in mapping_dict[en_phonemes[-1]]:
                local_score += 1
        elif len(en_phonemes) == 1 and len(jp_phonemes) >= 1:
            if en_phonemes[0] in mapping_dict and jp_phonemes[0] in mapping_dict[en_phonemes[0]]:
                local_score += 1
            elif en_phonemes[0] in mapping_dict and jp_phonemes[-1] in mapping_dict[en_phonemes[0]]:
                local_score += 1

        match_count += local_score
        total_notes += 1

    max_match = total_notes * 2
    score = match_count / max_match if max_match > 0 else 0.0
    return score, match_count, max_match


# ============================================================
# 7. メイン処理
# ============================================================

def main(jp_txt: str, en_txt: str, csv_path: str) -> None:
    # ---------- 入力読み込み ----------
    jp_lines = Path(jp_txt).read_text(encoding="utf-8").splitlines()
    en_lines_raw = Path(en_txt).read_text(encoding="utf-8").splitlines()
    if len(jp_lines) != len(en_lines_raw):
        print(f"[Warning] jp/en の行数が一致しません: jp={len(jp_lines)}, en={len(en_lines_raw)}")
    min_len = min(len(jp_lines), len(en_lines_raw))
    jp_lines = jp_lines[:min_len]
    en_lines_raw = en_lines_raw[:min_len]

    csv_rows = load_csv_rows(csv_path)
    csv_lookup = build_csv_lookup(csv_rows)

    # note index -> row
    index_to_row = {r["index"]: r for r in csv_rows}

    # ---------- 行ごとの EN 音節単位 en_units を作成 ----------
    line_data: List[Dict[str, Any]] = []
    for idx, (jp, en_raw) in enumerate(zip(jp_lines, en_lines_raw), start=1):
        en = en_raw
        en_ph = en_line_to_phonemes(en)
        en_syls = english_text_to_syllables(re.sub(r"[.,]", "", en))
        new_en_syls = en_syllables_to_string(en_syls)
        syls_display, en_ph_boxes = assign_en_arpabet_per_syllable_from_inputs(
            en=en,
            en_ph=en_ph,
            new_en_syls=new_en_syls,
        )
        en_units = []
        en_idx = 0
        for syl, ph_box in zip(syls_display, en_ph_boxes):
            pho_map = {}
            for p in ph_box:
                pho_map[str(en_idx)] = p
                en_idx += 1
            en_units.append({"syl": syl, "pho": pho_map})

        line_data.append({
            "line_index": idx,
            "jp_text": jp,
            "en_text": en,
            "en_units": en_units
        })

    # ---------- JP ひらがな -> CSV index へのマッピング ----------
    assignments: List[List[int]] = []
    ptr = 0
    logs: List[Dict[str, Any]] = []

    for rec in line_data:
        jp_text = rec["jp_text"]
        jp_chars = split_hiragana_sequence(jp_text)
        matched, ptr_after, warnings = map_one_line(jp_chars, csv_rows, ptr)
        assignments.append(matched)
        logs.append({
            "line_index": rec["line_index"],
            "jp_text": jp_text,
            "csv_index_range": (matched[0], matched[-1]) if matched else None,
            "matched_count": len(matched),
            "warnings": warnings,
        })
        ptr = ptr_after

    move_leading_longs_to_previous(assignments, csv_lookup)
    for rec, idx_list in zip(line_data, assignments):
        rec["csv_indices"] = idx_list

    # ---------- EN 音節を note に割り当て（en_unit を作る） ----------
    blank_indices = {r["index"] for r in csv_rows if (r.get("kana_lyric") or "") == ""}

    random.seed(12345)  # 再現性のため固定

    for rec in line_data:
        note_indices_full = rec["csv_indices"]
        en_units = rec["en_units"]
        use_indices = [ni for ni in note_indices_full if ni not in blank_indices]
        assigned = assign_units_to_notes(use_indices, en_units)
        for ni in use_indices:
            index_to_row[ni]["en_unit"] = assigned.get(ni, "")

    for r in csv_rows:
        if (r.get("kana_lyric") or "") == "":
            r["en_unit"] = ""

    # ---------- 各行のスコア計算 ----------
    results = []
    for rec in line_data:
        idx = rec["line_index"]
        jp_text = rec["jp_text"]
        csv_indices = rec["csv_indices"]
        score, matched, max_match = score_one_line(jp_text, csv_indices, index_to_row)
        results.append({
            "line_index": idx,
            "jp_text": jp_text,
            "score": score,
            "matched": matched,
            "max_match": max_match,
        })

    # ---------- 出力 ----------
    print("===== per-line sound scores =====")
    for r in results:
        print(
            f"Line {r['line_index']:02d}\tScore: {r['score']:.3f} "
            f"({r['matched']}/{r['max_match']})\tJP: {r['jp_text']}"
        )

    if results:
        mean_score = sum(r["score"] for r in results) / len(results)
    else:
        mean_score = 0.0
    print("\n===== summary =====")
    print(f"lines_used  : {len(results)}")
    print(f"sound_score : {mean_score:.3f}")

def normalize_particles(hira_line: str) -> str:
    # 文末の「へ」「は」を発音に対応したひらがなに置き換え
    hira_line = re.sub(r'へ(?=[\s。、！？\n]?$)', 'え', hira_line)
    hira_line = re.sub(r'は(?=[\s。、！？\n]?$)', 'わ', hira_line)
    return hira_line


# 関数化: hira_lines, en_lines, csv_path を受けて results を返す
def calc_sound_scores(hira_lines, en_lines, csv_path):
    hira_clean = [re.sub(r"[「」、。？, 　・！]", "", line) for line in hira_lines]
    jp_lines = hira_clean
    # jp_lines = hira_lines
    en_lines_raw = en_lines
    csv_rows = load_csv_rows(csv_path)
    csv_lookup = build_csv_lookup(csv_rows)
    index_to_row = {r["index"]: r for r in csv_rows}

    # 行ごとの EN 音節単位 en_units を作成
    line_data = []
    for idx, (jp, en_raw) in enumerate(zip(jp_lines, en_lines_raw), start=1):
        en = en_raw
        en_ph = en_line_to_phonemes(en)
        en_syls = english_text_to_syllables(re.sub(r"[.,]", "", en))
        new_en_syls = en_syllables_to_string(en_syls)
        syls_display, en_ph_boxes = assign_en_arpabet_per_syllable_from_inputs(
            en=en,
            en_ph=en_ph,
            new_en_syls=new_en_syls,
        )
        en_units = []
        en_idx = 0
        for syl, ph_box in zip(syls_display, en_ph_boxes):
            pho_map = {}
            for p in ph_box:
                pho_map[str(en_idx)] = p
                en_idx += 1
            en_units.append({"syl": syl, "pho": pho_map})
        line_data.append({
            "line_index": idx,
            "jp_text": jp,
            "en_text": en,
            "en_units": en_units
        })

    # JP ひらがな -> CSV index へのマッピング
    assignments = []
    ptr = 0
    logs = []
    for rec in line_data:
        jp_text = rec["jp_text"]
        jp_chars = split_hiragana_sequence(jp_text)
        matched, ptr_after, warnings = map_one_line(jp_chars, csv_rows, ptr)
        assignments.append(matched)
        logs.append({
            "line_index": rec["line_index"],
            "jp_text": jp_text,
            "csv_index_range": (matched[0], matched[-1]) if matched else None,
            "matched_count": len(matched),
            "warnings": warnings,
        })
        ptr = ptr_after

    move_leading_longs_to_previous(assignments, csv_lookup)
    for rec, idx_list in zip(line_data, assignments):
        rec["csv_indices"] = idx_list

    blank_indices = {r["index"] for r in csv_rows if (r.get("kana_lyric") or "") == ""}
    random.seed(12345)
    for rec in line_data:
        note_indices_full = rec["csv_indices"]
        en_units = rec["en_units"]
        use_indices = [ni for ni in note_indices_full if ni not in blank_indices]
        assigned = assign_units_to_notes(use_indices, en_units)
        for ni in use_indices:
            index_to_row[ni]["en_unit"] = assigned.get(ni, "")
    for r in csv_rows:
        if (r.get("kana_lyric") or "") == "":
            r["en_unit"] = ""

    results = []
    for rec in line_data:
        idx = rec["line_index"]
        jp_text = rec["jp_text"]
        en_text = rec["en_text"]
        csv_indices = rec["csv_indices"]
        # print(csv_indices)
        # print(jp_text)
        # print(en_text)
        score, matched, max_match = score_one_line(jp_text, csv_indices, index_to_row)
        results.append({
            "line_index": idx,
            "jp_text": jp_text,
            "en_text": en_text,
            "score": score,
            "matched": matched,
            "max_match": max_match,
        })
    return results

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python sound_score.py jp.txt en.txt yasasiisuiref_lyrics_template.csv")
        sys.exit(1)
    jp_lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    en_lines_raw = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
    csv_path = sys.argv[3]
    results = calc_sound_scores(jp_lines, en_lines_raw, csv_path)
    print("===== per-line sound scores =====")
    for r in results:
        print(
            f"Line {r['line_index']:02d}\tScore: {r['score']:.3f} "
            f"({r['matched']}/{r['max_match']})\tJP: {r['jp_text']}\tEN: {r['en_text']}"
        )
    if results:
        mean_score = sum(r["score"] for r in results) / len(results)
    else:
        mean_score = 0.0
    print("\n===== summary =====")
    print(f"lines_used  : {len(results)}")
    print(f"sound_score : {mean_score:.3f}")
