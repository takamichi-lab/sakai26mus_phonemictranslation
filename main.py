
import os
import yaml
from datetime import datetime
from translator import LLMTranslator
from scoring_new import score_translation
from prompts import TRANSLATION_PROMPT, CANDIDATE_TRANSLATION_PROMPT_USING_JPPHONEME
import pyopenjtalk
import nltk
from nltk.corpus import cmudict
from sentence_transformers import SentenceTransformer, util
from scoring_new import mapping_dict  # mapping_dict is now imported for phoneme equivalence

# === 設定ファイル読み込み ===
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

try:
    cmu_dict = cmudict.dict()
except LookupError:
    nltk.download('cmudict')
    cmu_dict = cmudict.dict()

from typing import List, Dict, Iterable, Tuple
import random
import re

CMU = cmudict.dict()  

mapping_dict_jp2en = {'I': ['IH', 'IY'], 'Z': ['JH'], 'a': ['AA', 'AE', 'AH', 'AW', 'AY', 'EH', 'ER'], 
    'ae': ['AY'], 'ai': ['AY'], 'au': ['AW'], 'b': ['B', 'V'], 'ch': ['CH'], 'd': ['D'], 
    'e': ['AE', 'EH', 'EY', 'IH'], 'g': ['G'], 'h': ['F', 'HH'], 'i': ['EY', 'IH'], 'k': ['K'], 
    'm': ['M'], 'n': ['N', 'NG'], 'o': ['AA', 'AH', 'AO', 'OW', 'OY'], 'o?': ['UH'], 'oe': ['OY'], 
    'oi': ['OY'], 'ou': ['OW'], 'p': ['P'], 'r': ['L', 'R'], 's': ['S', 'SH', 'TH'], 'sh': ['SH', 'S'], 
    't': ['CH', 'T'], 'ts': ['T'], 'u': ['UH', 'UW'], 'w': ['W'], 'y': ['Y'], 'z': ['DH', 'Z', 'ZH']
}

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def read_lyrics_from_txt(txt_file):
    """
    Read lyrics from a text file and separate kanji and hiragana parts.
    """
    with open(txt_file, 'r', encoding='utf-8') as f:
        original_lines = f.read().splitlines()
    
    jp_lines, hira_lines = [], []
    for line in original_lines:
        if line == "":
            jp_lines.append("")
            hira_lines.append("")
        elif "（" in line and "）" in line:
            jp_part = line.split("（")[0]
            hira_part = line.split("（")[1].split("）")[0]
            jp_lines.append(jp_part.strip())
            hira_lines.append(hira_part.strip())
        else:
            jp_lines.append(line)
            hira_lines.append("")
    
    return jp_lines, hira_lines

def create_yaml_from_lines(lines):
    """
    Create YAML content from a list of lines.
    """
    yaml_content = "lyrics:\n"
    for line in lines:
        if line == "":
            yaml_content += '  - ""\n'
        else:
            yaml_content += f'  - "{line}"\n'
    return yaml_content

def create_prompt(instruction, lyrics_data):
    """
    Creates a prompt for the model using the instruction and lyrics data.
    """
    formatted_lyrics = []
    for i, line in enumerate(lyrics_data['lyrics'], 1):
        if line.strip() == "":
            formatted_lyrics.append("")
        else:
            formatted_lyrics.append(f"{i}. {line}")
    
    lyrics_text = "\n".join(formatted_lyrics)
    
    return f"""
    ### Instruction:
    {instruction}

    ### Input:
    {lyrics_text}

    ### Output:
    """

def save_output_to_file(jp_lines, hira_lines, candidates, model_type, updated_en_lines=None, section_title=None, append=False, filepath=None, name=None, output_dir=None):
    """
    Save the translation results and scores to a file.
    If updated_en_lines is provided, append them as a new section.
    append=Trueなら追記モードで開く。
    section_titleでセクション見出しを指定可能。
    filepathを指定すればそのファイルに出力。
    """
    # output_dirが指定されていればそれを使い、なければ従来通り
    # if output_dir is None:
    #     output_dir = f"{name}/outputs_1_3_1_1"
    os.makedirs(output_dir, exist_ok=True)
    if filepath is None:
        # 1回目の呼び出し時のみタイムスタンプ付きファイル名を生成
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"translation_output_{model_type}_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)
    mode = "a" if append else "w"
    with open(filepath, mode, encoding="utf-8") as f:
        if section_title:
            f.write(f"\n{'-'*40}\n{section_title}\n{'-'*40}\n")
        if not append:
            f.write("=== Original Japanese Lyrics ===\n")
            for i, (jp, hira) in enumerate(zip(jp_lines, hira_lines), 1):
                if jp:
                    f.write(f"{i}. {jp}（{hira}）\n")
                else:
                    f.write(f"{i}.\n")
        if candidates:
            f.write("\n=== Translation Results ===\n")
            for cand_idx, candidate in enumerate(candidates):
                f.write(f"\n=== Candidate {cand_idx + 1} ===\n")
                for i, line in enumerate(candidate['translated_lines'], 1):
                    f.write(f"{i}. {line}\n")
                f.write("\n=== Translation Scores ===\n")
                f.write(f"Total Score: {candidate['total_score']}\n\n")
                f.write("Line-by-Line Scores:\n")
                for i, (jp, hira, en, score) in enumerate(zip(jp_lines, hira_lines, candidate['translated_lines'], candidate['scores']['line_scores']), 1):
                    if jp or en:
                        f.write(f"\nLine {i}:\n")
                        f.write(f"Japanese: {jp}\n")
                        f.write(f"English: {en}\n")
                        f.write(f"Japanese Phoneme: {score['jp_phoneme']}\n")
                        f.write(f"English Phoneme: {score['en_phoneme']}\n")
                        f.write(f"Sound Score: {score['sound_score']}\n")
                        f.write(f"Japanese Syllables: {score['jp_syl']}\n")
                        f.write(f"English Syllables: {score['en_syl']}\n")
                        f.write(f"Syllable Difference: {score['syllable_diff']}\n")
                        f.write(f"Syllable diff / Japanese syllables ratio: {1 - score['syllable_diff'] / score['jp_syl'] if score['jp_syl'] > 0 else 0}\n")
                        f.write(f"Semantic Similarity: {score['semantic_sim']}\n")
                        f.write(f"Sentence Naturality: {score['sentence_naturality_score']}\n")
                        f.write(f"First Consonant / Vowel Match: {score['first_consonant_match'], score['first_vowel_match']}\n")
                        f.write(f"Last Consonant / Vowel Match: {score['last_consonant_match'], score['last_vowel_match']}\n")
                        f.write(f"Score for Ranking (Semantic Similarity + Syllable Difference + sound score): {score['score_for_ranking']}\n")
    print(f"Output saved to: {filepath}")
    return filepath

def parse_translation_to_lines(translation, jp_lines):
    """
    Parse translation string to list of lines, handling numbered lines and empty lines.
    
    Args:
        translation (str): Raw translation string from LLM
        jp_lines (list): Original Japanese lines for length reference
        
    Returns:
        list: List of translated lines
    """
    translated_lines = []
    for line in translation.split('\n'):
        line = line.strip()
        if not line:
            translated_lines.append("")
            continue
        if line[0].isdigit():
            try:
                line_num = int(line.split('.')[0])    
                # 行番号を除去して翻訳を追加
                translated_line = line.split('.', 1)[1].strip()
                translated_lines.append(translated_line)
            except ValueError:
                continue
    # 残りの空行を追加
    while len(translated_lines) < len(jp_lines):
        translated_lines.append("")
    return translated_lines

def score_and_append_candidate(jp_lines, hira_lines, en_lines, candidates, lyric_name):
    """
    英語歌詞に対してスコアリングし、candidatesリストに追加する共通処理。
    エラーが発生した場合は、その候補をスキップして処理を継続する。
    """
    try:
        scores, jp_phoneme_lines, en_phoneme_lines = score_translation(jp_lines, hira_lines, en_lines, lyric_name)
        total_score = sum([line_score.get('score_for_ranking', 0) for line_score in scores['line_scores']])
        candidates.append({
            'translated_lines': en_lines,
            'scores': scores,
            'total_score': total_score
        })
        return scores, candidates
    except Exception as e: # これ追加している
        # エラーが発生した場合、デフォルト値で候補を追加（スコアは0）
        print(f"Error scoring candidate with English lines: {en_lines}\nError: {e}")
        candidates.append({
            'translated_lines': en_lines,
            'scores': {'line_scores': [{}] * len(jp_lines)},
            'total_score': float('-inf')  
        })
        return {'line_scores': [{}] * len(jp_lines)}, candidates

def create_fixed_linewise_prompt_using_jpphoneme(jp_lines, hira_lines, current_en_lines, first_phonemes, last_phonemes, scores):
    """
    各行ごとに日本語歌詞・現行英語歌詞・固定first/last英語音素をまとめてプロンプト化。
    空行は空行として出力することを明記。
    """
    if not hira_lines:
        return 0
    hira_clean = re.sub(r'[^ぁ-ゖ]', '', str(hira_lines))
    
    line_scores = scores['line_scores'] 

    input_blocks = []
    for idx, (jp, hira, en, first, last, line_score) in enumerate(zip(jp_lines,hira_lines, current_en_lines, first_phonemes, last_phonemes, line_scores), 1):
        if jp.strip() == "":
            input_blocks.append("")
        else:
            block = (
                f"[Line {idx}]\n"
                f"Japanese lyric: {jp}\n"
                f"Current English lyric: {en}\n"
                f"Japanese first phoneme: {first}\n"
                f"Japanese last phoneme: {last}\n"
                f"The current Japanese syllable count: {line_score['jp_syl']}\n"
                f"The current English syllable count: {line_score['en_syl']}\n"
                f"Maximum words: {int(line_score['jp_syl']*1.2)}\n"
                f"Minimum words: {int(line_score['jp_syl']*0.8)}\n"
                f"The current difference in the number of syllables between Japanese and English: {line_score['syllable_diff']}\n"
                f"The current degree of similarity in meaning between Japanese and English: {line_score['semantic_sim']}"
            )
            input_blocks.append(block)
    input_text = '\n\n'.join(input_blocks)
    prompt = f"""
    ### Instruction:
    {CANDIDATE_TRANSLATION_PROMPT_USING_JPPHONEME}

    ### Input:
    {jp_lines}
    {input_text}

    ### Output:
    """
    return prompt

def update_lyrics_with_fixed_jp_phoneme_linewise(jp_lines, hira_lines, current_en_lines, can_first_phonemes, can_last_phonemes, scores, num_initial_candidates, lyric_name, model_type='chatgpt', temperatures=None, max_retries=3):
    """
    LLMを1回だけ呼び出し、全行分の歌詞を一括で更新する（各行で異なる固定単語を指定）。
    空行は空行として出力されることを保証。
    エラーが発生した場合は、最大max_retries回まで再試行する。
    """
    prompt = create_fixed_linewise_prompt_using_jpphoneme(jp_lines, hira_lines, current_en_lines, can_first_phonemes, can_last_phonemes, scores)
    translator = LLMTranslator(model_type=model_type)
    for retry_count in range(max_retries):
        try:
            outputs = translator.translate(prompt, num_candidates=num_initial_candidates, temperatures=temperatures)
            candidates_updated = []
            if outputs:
                for cand_idx, output in enumerate(outputs):
                    translated_lines = parse_translation_to_lines(output, jp_lines)
                    scores, candidates_updated = score_and_append_candidate(jp_lines, hira_lines, translated_lines, candidates_updated, lyric_name)
                return candidates_updated
            else:
                if retry_count < max_retries - 1:
                    print(f"Warning: No outputs received. Retrying... ({retry_count + 1}/{max_retries})")
                    continue
                else:
                    print("Warning: No outputs received after all retries. Returning empty candidates.")
                    return []
        except Exception as e:
            print(f"Error occurred during translation/scoring (attempt {retry_count + 1}/{max_retries}): {type(e).__name__}: {e}")
            if retry_count < max_retries - 1:
                print("Retrying with LLM call...")
                continue
            else:
                print("Max retries reached. Returning empty candidates.")
                return []
    return []

def update_lyrics_with_fixed_strategy_using_jpphoneme(jp_lines, hira_lines, jp_phoneme_lines, current_en_lines, scores, mapping_dict_jp2en, num_initial_candidates, lyric_name, model_type='chatgpt', temperatures=None):
    updated_en_lines = []
    first_phonemes = []
    last_phonemes = []
    for jp, hira, jp_phoneme, current_en in zip(jp_lines, hira_lines, jp_phoneme_lines, current_en_lines):
        if jp is None or jp == "" or str(jp).strip().lower() == "none":
            first_phonemes.append([])
            last_phonemes.append([])
            continue

        if isinstance(jp_phoneme, list):
            phonemes = jp_phoneme
        elif isinstance(jp_phoneme, str):
            phonemes = jp_phoneme.strip().split()
        else:
            phonemes = []

        if not phonemes:
            first_phonemes.append([])
            last_phonemes.append([])
            continue

        first_jp_phoneme = phonemes[0]
        last_jp_phoneme = phonemes[-1]

        first_phonemes.append([first_jp_phoneme])
        last_phonemes.append([last_jp_phoneme])

    candidates_updated = update_lyrics_with_fixed_jp_phoneme_linewise(
        jp_lines, hira_lines, current_en_lines, first_phonemes, last_phonemes, scores, num_initial_candidates, lyric_name, model_type=model_type, temperatures=temperatures
    )
    return candidates_updated

def main(
    lyric_name: str = None, model_type: str = None, num_initial_candidates: int = None, num_update_rounds: int = None,
    score_weights: list = None, output_dir: str = None, temperatures: list = None, prompt_type: str = None):
    # configからデフォルト値を取得（保険でおいておくだけ)
    if lyric_name is None:
        lyric_name = config.get("lyric_name", "yumetourou")
    if model_type is None:
        model_type = config.get("model_type", "chatgpt")
    if num_initial_candidates is None:
        num_initial_candidates = config.get("num_initial_candidates", 3)
    if num_update_rounds is None:
        num_update_rounds = config.get("num_update_rounds", 100)
    if score_weights is None:
        score_weights = config.get("score_weights", [1,3,1,1])
    if output_dir is None:
        output_dir = config.get("output_dir", "outputs_1_3_1_1")
    if temperatures is None:
        temperatures = config.get("temperatures", [0.0, 0.5, 1.0])
    if prompt_type is None:
        prompt_type = config.get("prompt_type", "TRANSLATION_PROMPT")
    # 0) 入力準備
    jp_lines, hira_lines = read_lyrics_from_txt(f'lyric_{lyric_name}.txt')
    yaml_content = create_yaml_from_lines(jp_lines)
    lyrics_data = yaml.safe_load(yaml_content)
    if prompt_type == "TRANSLATION_PROMPT":
        prompt_type = TRANSLATION_PROMPT
    prompt = create_prompt(prompt_type, lyrics_data)


    # 1) 初回：翻訳候補を生成してスコア付け
    translator = LLMTranslator(model_type=model_type)
    translations = translator.translate(prompt, num_candidates=num_initial_candidates, temperatures=temperatures)
    if not translations:
        print("Translation failed")
        return


    # translations -> candidates（スコア入りの辞書配列）へ
    candidates = []
    for translation in translations:
        translated_lines = parse_translation_to_lines(translation, jp_lines)
        scores, candidates = score_and_append_candidate(jp_lines, hira_lines, translated_lines, candidates, lyric_name)

    def pick_best(cands):
        # cands が dict 単体で返るケースにも安全に対応
        if isinstance(cands, dict):
            cands = [cands]
        if not cands:
            return None
        return max(cands, key=lambda c: c.get('total_score', float('-inf')))

    best_candidate = pick_best(candidates)
    if best_candidate is None:
        print("No valid candidate after initial scoring")
        return

    # 2) 初回ベストだけ保存（新規作成）
    print(output_dir)
    filepath = save_output_to_file(jp_lines, hira_lines,
        [best_candidate], 
        model_type, section_title='=== Round 0: Best Translation Candidate ===', append=False,
        name=lyric_name, output_dir=output_dir
        )

    # 3) ラウンド更新を for で回す
    current_best = best_candidate

    for round_idx in range(1, num_update_rounds + 1):
        try:
            # 現在ベストのスコアや音素列を用意
            curr_en_lines = current_best['translated_lines']
            curr_scores, jp_phoneme_lines, en_phoneme_lines = score_translation(
                jp_lines, hira_lines, curr_en_lines, lyric_name
            )

            candidates_updated = update_lyrics_with_fixed_strategy_using_jpphoneme(
                jp_lines, hira_lines, jp_phoneme_lines, curr_en_lines,
                scores=curr_scores, mapping_dict_jp2en=mapping_dict_jp2en, num_initial_candidates=num_initial_candidates, lyric_name=lyric_name, model_type=model_type, temperatures=temperatures)

            best_updated = pick_best(candidates_updated)
            if best_updated is None:
                print(f"[Round {round_idx}] No updated candidate; stop.")
                break

            # そのラウンドのベストだけ追記保存
            save_output_to_file(
                jp_lines, hira_lines, [best_updated], model_type,
                section_title=f'=== Round {round_idx}: Best Updated Lyrics ===',
                append=True, filepath=filepath, name=lyric_name, output_dir=output_dir
            )

            # 次ラウンドの起点を更新
            current_best = best_updated
        except Exception as e:
            print(f"[Round {round_idx}] Error occurred: {type(e).__name__}: {e}")
            print(f"[Round {round_idx}] Retrying with LLM call...")
            try:
                # エラーが発生した場合、再度スコアリングとLLM呼び出しを実行
                curr_en_lines = current_best['translated_lines']
                curr_scores, jp_phoneme_lines, en_phoneme_lines = score_translation(
                    jp_lines, hira_lines, curr_en_lines, lyric_name
                )
                candidates_updated = update_lyrics_with_fixed_strategy_using_jpphoneme(
                    jp_lines, hira_lines, jp_phoneme_lines, curr_en_lines,
                    scores=curr_scores, mapping_dict_jp2en=mapping_dict_jp2en, num_initial_candidates=num_initial_candidates, model_type=model_type, temperatures=temperatures)
                
                best_updated = pick_best(candidates_updated)
                if best_updated is None:
                    print(f"[Round {round_idx}] No updated candidate after retry; skipping this round.")
                    continue
                
                save_output_to_file(
                    jp_lines, hira_lines, [best_updated], model_type,
                    section_title=f'=== Round {round_idx}: Best Updated Lyrics (After Retry) ===',
                    append=True, filepath=filepath, name=lyric_name, output_dir=output_dir
                )
                
                current_best = best_updated
            except Exception as retry_e:
                print(f"[Round {round_idx}] Retry also failed: {type(retry_e).__name__}: {retry_e}")
                print(f"[Round {round_idx}] Skipping this round and continuing...")
                continue

    print(f"Done. Output written to: {filepath}")

if __name__ == "__main__":
    main() 