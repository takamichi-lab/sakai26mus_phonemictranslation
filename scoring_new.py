
import re
import epitran
from epitran.simple import SimpleEpitran
import syllables
from sentence_transformers import SentenceTransformer, util
from all_inclusive import calc_sound_scores
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from fastdtw import fastdtw
from panphon import FeatureTable
import pyopenjtalk
import nltk
from nltk.corpus import cmudict
nltk.download('cmudict')
CMU = cmudict.dict()

# === 設定ファイル読み込み ===
import os
import yaml
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
score_weights = config.get("score_weights", [1,3,1,1])

# Initialize models
epi_jp = SimpleEpitran("jpn-Hira")
epi_en = epitran.Epitran("eng-Latn")
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
ft = FeatureTable()
# CMUdictの読み込み
cmu_dict = cmudict.dict()

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# 日英両方に対するIPA記号の処理
# 1. 破擦音・合字（分けない）
ligatures = [
    't͡ɕ', 'd͡ʑ', 't͡ʃ', 'd͡ʒ', 't͡s', 'd͡z', 't͡θ', 'd͡ð'
]
# 2. 上付き文字（ʲなど）を含む結合音（分けない）
superscript_units = [
    'kʲ', 'gʲ', 'mʲ', 'bʲ', 'pʲ', 'ɾʲ', 'ɸʲ', 'ɰʲ', 'tʲ', 'dʲ', 'ʑʲ', 'ɡʲ', 'ɹ̩', 'ɖʲ', 'ɯ̃'
]
# 3. 単独IPA記号
base_ipa_units = [
    'a', 'i', 'u', 'e', 'o', 'ɯ', 'ə', 'ɛ', 'æ', 'ɑ', 'ʌ', 'ɪ', 'ʊ', 'ɔ', 'ɹ', 'ɚ',
    'p', 'b', 't', 'd', 'k', 'g', 's', 'z', 'ʃ', 'ʒ', 'f', 'v', 'θ', 'ð', 'm', 'n', 'ŋ',
    'l', 'r', 'h', 'ɾ', 'ɰ', 'ç', 'ɲ', 'ʔ', 'ɴ', 'j', 'w', 'ʲ', '̩'
]
# ここの定義も要確認!

# ソートしてマッチ優先度を調整
all_tokens = sorted(ligatures + superscript_units + base_ipa_units, key=lambda x: -len(x))

def tokenize_ipa_custom(ipa: str):
    tokens = []
    i = 0
    while i < len(ipa):
        matched = False
        # 長母音記号を展開（例：ɯː → ɯɯ）
        if i + 1 < len(ipa) and ipa[i + 1] == 'ː':
            tokens.append(ipa[i])
            tokens.append(ipa[i])
            i += 2
            continue
        if ipa[i] == 'ː':
            i += 1
            continue
        for pat in all_tokens:
            if ipa.startswith(pat, i):
                tokens.append(pat)
                i += len(pat)
                matched = True
                break
        if not matched:
            tokens.append(ipa[i])
            i += 1
    return tokens

# 英語歌詞の処理
def clean_word(word):
    # word = word.replace("-", " ")
    return re.sub(r"[^\w']", '', word).lower()

# 各行をCMUdictの音素に変換
def line_to_phonemes(line):
    words = line.strip().split()
    phonemes = []
    for word in words:
        cleaned = clean_word(word)
        if cleaned in cmu_dict:
            # 複数発音がある場合は最初を使う（必要に応じて変更可）
            phonemes.extend(cmu_dict[cleaned][0])
        else:
            phonemes.append(f"[{cleaned}]")  # 辞書にない単語は記号付きで表示
    return phonemes


# 日本語音素列に関するコード
def normalize_particles(hira_line: str) -> str:
    # 文末の「へ」「は」を発音に対応したひらがなに置き換え
    hira_line = re.sub(r'へ(?=[\s。、！？\n]?$)', 'え', hira_line)
    hira_line = re.sub(r'は(?=[\s。、！？\n]?$)', 'わ', hira_line)
    return hira_line

def normalize_japanese_phonemes(hira):
    hira = hira.strip()
    if not hira:
        return []

    try:
        phoneme_str = pyopenjtalk.g2p(hira, kana=False)
        tokens = phoneme_str.split()
        normalized = ["t" if token == "cl" else token for token in tokens if token != "pau"]
        return normalized
    except Exception as e:
        print(f"行の処理中にエラー: {hira} → {e}")
        return []

en_vowels = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW']
en_consonants = ['B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R', 'S', 'SH', 'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH']

jp_vowels = ['a', 'i', 'u', 'e', 'o']
jp_consonants = ['p', 'b', 't', 'd', 'k', 'g', 'c', 's', 'z', 'h', 'm', 'n', 'r', 'w', 'j', 'ts', 'ch', 'sh']

def extract_cv_jp(tokens):
    # 先頭が母音の場合は子音なしで返す
    if tokens and tokens[0] in jp_vowels:
        return None, tokens[0]
    else:
        return tokens[0], tokens[1]

def extract_cv_reverse_jp(tokens):
    if tokens and tokens[-2] in jp_consonants:
        return tokens[-2], tokens[-1]
    else:
        return None, tokens[-1]

def extract_cv_en(tokens, pos=0):
    """
    英語音素列からpos番目のCVペアを抽出する。
    例: tokens=[AY, AY, L]
    pos=0 → (None, AY)
    pos=1 → (None, AY)
    pos=2 → (L, None)
    """
    n = len(tokens)
    if n == 0:
        return None, None
    # 先頭が母音
    if pos == 0 and tokens[0] in en_vowels:
        return None, tokens[0]
    # pos番目のCVペアを探す
    idx = 0
    found = 0
    while idx < n:
        # 子音+母音
        if idx+1 < n and tokens[idx] in en_consonants and tokens[idx+1] in en_vowels:
            if found == pos:
                return tokens[idx], tokens[idx+1]
            found += 1
            idx += 2
        # 子音+子音
        elif idx+1 < n and tokens[idx] in en_consonants and tokens[idx+1] in en_consonants:
            if found == pos:
                return tokens[idx], None
            found += 1
            idx += 1
        # 母音単独
        elif tokens[idx] in en_vowels:
            if found == pos:
                return None, tokens[idx]
            found += 1
            idx += 1
        else:
            idx += 1
    # それ以外はNone
    return None, None

# 末尾のCVペアを返す
# 例: D, EY, EY → (D, EY) / D, L → (L, None)
def extract_cv_reverse_en(tokens):
    n = len(tokens)
    if n == 0:
        return None, None
    # 最後が母音
    if tokens[-1] in en_vowels:
        # 直前の子音を探す
        for i in range(n-2, -1, -1):
            if tokens[i] in en_consonants:
                return tokens[i], tokens[-1]
        return None, tokens[-1]
    # 最後が子音
    elif tokens[-1] in en_consonants:
        return tokens[-1], None
    return None, None

# これが問題
mapping_dict = {
    'AA': {'a', 'o'}, 'AE': {'a', 'e'}, 'AH': {'a', 'o'}, 'AO': {'o'}, 'AW': {'au', 'a'},
    'AY': {'ae', 'ai', 'a'}, 'EH': {'a', 'e'}, 'ER': {'a'}, 'EY': {'e', 'i'}, 'IH': {'i', 'e', 'I'},
    'IY': {'I'}, 'OW': {'ou', 'o'}, 'OY': {'oe', 'oi', 'o'}, 'UH': {'u', 'o'}, 'UW': {'u'},
    'B': {'b'}, 'CH': {'ch', 't'}, 'D': {'d'}, 'DH': {'z'}, 'F': {'h'}, 'G': {'g'}, 'HH': {'h'},
    'JH': {'Z'}, 'K': {'k'}, 'L': {'r'}, 'M': {'m'}, 'N': {'n'}, 'NG': {'n'}, 'P': {'p'},
    'R': {'r'}, 'S': {'s', 'sh'}, 'SH': {'s', 'sh'}, 'T': {'t', 'ts'}, 'TH': {'s'}, 'V': {'b'},
    'W': {'w'}, 'Y': {'y'}, 'Z': {'z'}, 'ZH': {'z'}
}


def match_phoneme_sound(j, e):
    # e（英語音素）がmapping_dictにあり、j（日本語音素）がその集合に含まれていれば1点、それ以外は0点
    if e in mapping_dict and j in mapping_dict[e]:
        return 1
    return 0

def ipa_to_vec(token, tokens):
    vec_list = ft.word_to_vector_list(token, numeric=True)
    return vec_list[0] if vec_list else None

def compute_dtw_path_and_vectors(jp_tokens, en_tokens):
    jp_vecs = [ipa_to_vec(t, jp_tokens) for t in jp_tokens]
    en_vecs = [ipa_to_vec(t, en_tokens) for t in en_tokens]
    if any(v is None for v in jp_vecs + en_vecs): 
        return None, None, None
    distance, path = fastdtw(jp_vecs, en_vecs, dist=cosine)
    return path, jp_tokens, en_tokens

def is_similar_phoneme_pair(en_phoneme_raw, jp_phoneme, mapping_dict):
    en_phoneme = ''.join(filter(str.isalpha, en_phoneme_raw.upper()))  # AH1 → AH
    jp_phoneme = jp_phoneme.strip().lower()
    return en_phoneme in mapping_dict and jp_phoneme in mapping_dict[en_phoneme]

def evaluate_alignment_similarity(path, phonemes_jp, phonemes_en, mapping_dict):
    aligned_pairs = []
    similar_count = 0
    total_count = 0
    mismatches = []

    # pathがNoneの場合はデフォルト値を返す
    if path is None:
        return 0.0, aligned_pairs, mismatches

    for j_idx, e_idx in path:
        if j_idx >= len(phonemes_jp) or e_idx >= len(phonemes_en):
            continue

        jp_p = phonemes_jp[j_idx].strip().lower()
        en_p = phonemes_en[e_idx]

        total_count += 1
        if en_p in mapping_dict and jp_p in mapping_dict[en_p]:
        # is_similar_phoneme_pair(en_p, jp_p, mapping_dict):
            similar_count += 1
            aligned_pairs.append((jp_p, en_p, True))
        else:
            mismatches.append((jp_p, en_p))
            aligned_pairs.append((jp_p, en_p, False))

    score = similar_count / total_count if total_count > 0 else 0.0
    return score, aligned_pairs, mismatches



def count_japanese_syllables(hira_line):
    if not hira_line:
        return 0
    hira_clean = re.sub(r'[^ぁ-ゖ]', '', str(hira_line))
    return len(hira_clean)

def count_english_syllables(eng_line):
    if not eng_line:
        return 0

    phones = []
    for w in eng_line.split():
        key = w.lower()
        if key in CMU:
            # 複数発音がある場合は最初の発音を使用
            phones.extend(CMU[key][0])
        else:
            # 未登録語はスキップ（音節にカウントしない）
            continue

    # 音素列をスペース区切りに（デバッグや確認用）
    phoneme_str = " ".join(phones)

    # ストレス番号（0,1,2）を含む音素の数をカウント
    syllable_count = sum(1 for p in phones if any(s in p for s in ["0", "1", "2"]))

    return syllable_count

def calc_line_similarity(jp_line, en_line):
    if not (isinstance(jp_line, str) and isinstance(en_line, str)):
        return 0
    try:
        emb = model.encode([jp_line, en_line])
        return round(util.cos_sim(emb[0], emb[1]).item(), 4)
    except:
        return 0

from openai import OpenAI
import re

client = OpenAI()

SYSTEM_PROMPT = """
You are an expert native speaker of English and a rigorous linguistic judge.

Your task:
- Evaluate how natural and fluent the given English sentence is for a native speaker.
- Return a single floating point number between 0 and 1 (inclusive) with EXACTLY two decimal places.
- 0.00 = completely ungrammatical / very unnatural
- 1.00 = perfectly natural and idiomatic
- Consider grammar, word choice, collocations, and overall fluency.

IMPORTANT:
- Output ONLY the numeric score (e.g., "0.86") and NOTHING ELSE.
- Do not add explanations, text, or symbols. Just the number.
"""

def _call_gpt_for_score(sentence: str) -> str:
    """
    GPTに1回だけ問い合わせて、生の文字列（モデルの出力）を返すヘルパー。
    """
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": sentence},
        ],
        temperature=0.0,  # 再現性重視
    )
    return response.choices[0].message.content.strip()

def _parse_score(raw: str):
    """
    モデル出力（文字列）から 0〜1 の float を取り出す。
    成功すれば float を返し、失敗すれば None を返す。
    """
    # 数字だけの行ならそのまま
    candidate = raw.strip()
    
    # 「数値だけ」かどうかを一応チェック
    if not re.fullmatch(r"[0-1](\.\d+)?", candidate):
        return None
    
    try:
        value = float(candidate)
    except ValueError:
        return None
    
    if 0.0 <= value <= 1.0:
        # 少数第2位に丸めてから返す
        return round(value, 2)
    else:
        return None

def acceptability(en: str, max_retries: int = 3) -> float:
    """
    英文 en を GPT-4.1-mini に評価させ、
    0〜1 の自然さスコア（少数第2位まで）を返す関数。

    例:
        sentence_naturality_score = acceptability("I drove my car without any plan")
    """
    for _ in range(max_retries):
        raw = _call_gpt_for_score(en)
        score = _parse_score(raw)
        if score is not None:
            return score
    return 0.50


def score_translation(jp_lines, hira_lines, en_lines, lyric_name):
    scores = {
        'line_scores': [],
        'section_scores': [],
        'overall_sim_score': 0
    }
    jp_phoneme_lines = []
    en_phoneme_lines = []

    template_csv_path = f"{lyric_name}_lyrics_template.csv"
    sound_scores = calc_sound_scores(hira_lines, en_lines, template_csv_path)
    
    sound_scores_df = pd.DataFrame(sound_scores)
    
    # Process each line
    for jp, hira, en in zip(jp_lines, hira_lines, en_lines):
        if jp is None or jp == "" or str(jp).strip().lower() == "none":
            scores['line_scores'].append({
                'en_phoneme': "",
                'jp_phoneme': "",
                'jp_syl': 0,
                'en_syl': 0,
                'syllable_diff': 0,
                'semantic_sim': 0,
                'score_for_ranking': 0,
                'first_consonant_match': "",
                'first_vowel_match': "",
                'last_consonant_match': "",
                'last_vowel_match': "",
                'sound_score': 0,
                'sentence_naturality_score': 0,
            })
            jp_phoneme_lines.append("")
            en_phoneme_lines.append("")
            continue

            
        # Convert to IPA
        hira_clean = normalize_particles(re.sub(r"[「」、。？, 　・！]", "", str(hira))) 
        ipa_jp = epi_jp.transliterate(hira_clean)
        ipa_en = epi_en.transliterate(str(en)).replace(" ", "").replace("　", "").replace(",", "").replace("\"", "").replace("?", "").replace("？", "").replace("\’", "").replace("‘", "").replace(":", "").replace("-", "").replace("“", "").replace("”", "").replace(".", "").replace("…", "").replace("!", "").replace(";", "")

        # Tokenize
        jp_tokens = tokenize_ipa_custom(ipa_jp)
        en_tokens = tokenize_ipa_custom(ipa_en)

        # 英語の音素列を取得．これで数字無しの音素列に
        en_phoneme_line = [re.sub(r'\d+', '', p).upper() for p in line_to_phonemes(en)]

        # 日本語の音素列を取得
        jp_phoneme_line = normalize_japanese_phonemes(hira)
        
        # Calculate scores
        # 音素一致
        if not jp_phoneme_line or not en_phoneme_line:
            fc, fv, lc, lv, ec, ev, elc, elv = None, None, None, None, None, None, None, None
        else:
            fc, fv = extract_cv_jp(jp_phoneme_line)
            lc, lv = extract_cv_reverse_jp(jp_phoneme_line)
            ec, ev = extract_cv_en(en_phoneme_line)
            elc, elv = extract_cv_reverse_en(en_phoneme_line)

        # すべてのスコアでエラーが起こらないように場合分け
        if fc is None and fv is not None:
            score_fc = 0
            score_fv = match_phoneme_sound(fv, ev) if ev else 0
        else:
            score_fc = match_phoneme_sound(fc, ec) if (fc is not None and ec is not None) else 0
            score_fv = match_phoneme_sound(fv, ev) if (fv is not None and ev is not None) else 0
        score_lc = match_phoneme_sound(lc, elc) if (lc is not None and elc is not None) else 0
        score_lv = match_phoneme_sound(lv, elv) if (lv is not None and elv is not None) else 0

        # DTW関連
        if not jp_tokens or not en_tokens:
            path, jp_used, en_used = None, None, None
            phoneme_sound_score, aligned_pairs, mismatches = None, [], []
        else:
            path, jp_used, en_used = compute_dtw_path_and_vectors(jp_tokens, en_tokens)
            phoneme_sound_score, aligned_pairs, mismatches = evaluate_alignment_similarity(path, jp_phoneme_line, en_phoneme_line, mapping_dict)

        # 音節・意味
        jp_syl = count_japanese_syllables(hira)
        en_syl = count_english_syllables(en)
        syl_diff = abs(jp_syl - en_syl)
        sim_line = calc_line_similarity(jp, en)

        # print(hira_clean)
        score_row = sound_scores_df[sound_scores_df["jp_text"] == hira_clean]
        phoneme_sound_score_new = score_row["score"].values[0] if not score_row.empty else 0
        sentence_naturality_score = acceptability(en)
        
        
        if jp == "None":
            continue
        else:
            scores['line_scores'].append({
                'en_phoneme': en_phoneme_line,
                'jp_phoneme': jp_phoneme_line,
                'jp_syl': jp_syl,
                'en_syl': en_syl,
                'syllable_diff': syl_diff,
                'semantic_sim': sim_line,
                'score_for_ranking': score_weights[0]*phoneme_sound_score_new + score_weights[1]*sim_line + score_weights[2]*(1 - syl_diff/jp_syl) + score_weights[3]*sentence_naturality_score,
                'first_consonant_match': score_fc,
                'first_vowel_match': score_fv,
                'last_consonant_match': score_lc,
                'last_vowel_match': score_lv,
                'sound_score': phoneme_sound_score_new, 
                'sentence_naturality_score': sentence_naturality_score,
            })
        jp_phoneme_lines.append(jp_phoneme_line)
        en_phoneme_lines.append(en_phoneme_line)
    
    # Calculate section scores．ここは一旦無視．そもそもLLM出力が入力と同じ形態にできない
    section_jp = []
    section_en = []
    for jp, en in zip(jp_lines, en_lines):
        if not (jp or en):
            if section_jp and section_en:
                jp_text = "\n".join(section_jp)
                en_text = "\n".join(section_en)
                try:
                    emb = model.encode([jp_text, en_text])
                    similarity = round(util.cos_sim(emb[0], emb[1]).item(), 4)
                except:
                    similarity = 0
                scores['section_scores'].append(similarity)
            section_jp, section_en = [], []
        else:
            section_jp.append(str(jp))
            section_en.append(str(en))
    
    # Calculate overall score
    if jp_lines and en_lines:
        jp_all = "\n".join(filter(None, jp_lines))
        en_all = "\n".join(filter(None, en_lines))
        try:
            emb_all = model.encode([jp_all, en_all])
            scores['overall_sim_score'] = round(util.cos_sim(emb_all[0], emb_all[1]).item(), 4)
        except:
            scores['overall_sim_score'] = 0
    
    return scores, jp_phoneme_lines, en_phoneme_lines 