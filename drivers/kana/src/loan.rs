//! A word of English as Japanese says it: its phonemes in kana, by the rules
//! loan words are written by.

/// The kana of each consonant before あ, い, う, え and お.
#[rustfmt::skip]
const ROWS: [(&str, [&str; 5]); 26] = [
    ("", ["ア", "イ", "ウ", "エ", "オ"]),
    ("p", ["パ", "ピ", "プ", "ペ", "ポ"]),
    ("b", ["バ", "ビ", "ブ", "ベ", "ボ"]),
    ("v", ["バ", "ビ", "ブ", "ベ", "ボ"]),
    ("t", ["タ", "ティ", "トゥ", "テ", "ト"]),
    ("d", ["ダ", "ディ", "ドゥ", "デ", "ド"]),
    ("k", ["カ", "キ", "ク", "ケ", "コ"]),
    ("ɡ", ["ガ", "ギ", "グ", "ゲ", "ゴ"]),
    ("f", ["ファ", "フィ", "フ", "フェ", "フォ"]),
    ("hw", ["ファ", "フィ", "フ", "フェ", "フォ"]),
    ("s", ["サ", "シ", "ス", "セ", "ソ"]),
    ("θ", ["サ", "シ", "ス", "セ", "ソ"]),
    ("z", ["ザ", "ジ", "ズ", "ゼ", "ゾ"]),
    ("ð", ["ザ", "ジ", "ズ", "ゼ", "ゾ"]),
    ("ʃ", ["シャ", "シ", "シュ", "シェ", "ショ"]),
    ("ʧ", ["チャ", "チ", "チュ", "チェ", "チョ"]),
    ("ʤ", ["ジャ", "ジ", "ジュ", "ジェ", "ジョ"]),
    ("ʒ", ["ジャ", "ジ", "ジュ", "ジェ", "ジョ"]),
    ("h", ["ハ", "ヒ", "フ", "ヘ", "ホ"]),
    ("m", ["マ", "ミ", "ム", "メ", "モ"]),
    ("n", ["ナ", "ニ", "ヌ", "ネ", "ノ"]),
    ("ŋ", ["ンガ", "ンギ", "ング", "ンゲ", "ンゴ"]),
    ("l", ["ラ", "リ", "ル", "レ", "ロ"]),
    ("ɹ", ["ラ", "リ", "ル", "レ", "ロ"]),
    ("w", ["ワ", "ウィ", "ウ", "ウェ", "ウォ"]),
    ("j", ["ヤ", "イ", "ユ", "イェ", "ヨ"]),
];

/// Each vowel's place in a row, and what is said after it.
#[rustfmt::skip]
const VOWELS: [(char, usize, &str); 21] = [
    ('A', 3, "ー"), ('I', 0, "イ"), ('O', 4, "ー"), ('Q', 4, "ー"), ('W', 0, "ウ"), ('Y', 4, "イ"),
    ('i', 1, "ー"), ('u', 2, "ー"), ('ɔ', 4, "ー"), ('ɜ', 0, "ー"), ('a', 0, ""), ('æ', 0, ""),
    ('ɑ', 4, ""), ('ɒ', 4, ""), ('ə', 0, ""), ('ɐ', 0, ""), ('ʌ', 0, ""), ('ɛ', 3, ""), ('ɪ', 1, ""),
    ('ᵻ', 1, ""), ('ʊ', 2, ""),
];

/// Names whose usual kana are not what the rules make of their English: taken
/// from their spelling, from another language, or long ago.
#[rustfmt::skip]
const USUAL: [(&str, &str); 140] = [
    ("adidas", "アディダス"), ("africa", "アフリカ"), ("airbnb", "エアビーアンドビー"),
    ("alex", "アレックス"), ("alexander", "アレクサンダー"), ("america", "アメリカ"),
    ("amsterdam", "アムステルダム"), ("andrew", "アンドリュー"), ("angeles", "アンゼルス"),
    ("anna", "アンナ"), ("argentina", "アルゼンチン"), ("asia", "アジア"), ("athens", "アテネ"),
    ("australia", "オーストラリア"), ("barcelona", "バルセロナ"), ("beijing", "ペキン"),
    ("belgium", "ベルギー"), ("benjamin", "ベンジャミン"), ("berlin", "ベルリン"),
    ("britain", "ブリテン"), ("brussels", "ブリュッセル"), ("busan", "プサン"),
    ("california", "カリフォルニア"), ("canada", "カナダ"), ("canon", "キャノン"),
    ("catherine", "キャサリン"), ("chicago", "シカゴ"), ("christopher", "クリストファー"),
    ("copenhagen", "コペンハーゲン"), ("daniel", "ダニエル"), ("david", "デイビッド"),
    ("dubai", "ドバイ"), ("dublin", "ダブリン"), ("edinburgh", "エディンバラ"),
    ("egypt", "エジプト"), ("elizabeth", "エリザベス"), ("emily", "エミリー"),
    ("europe", "ヨーロッパ"), ("excel", "エクセル"), ("ferrari", "フェラーリ"),
    ("florence", "フローレンス"), ("florida", "フロリダ"), ("frankfurt", "フランクフルト"),
    ("gemini", "ジェミニ"), ("geneva", "ジュネーブ"), ("hamburg", "ハンブルク"),
    ("hanoi", "ハノイ"), ("hawaii", "ハワイ"), ("hitachi", "ヒタチ"), ("hong", "ホン"),
    ("huawei", "ファーウェイ"), ("hyundai", "ヒョンデ"), ("ikea", "イケア"), ("india", "インド"),
    ("indonesia", "インドネシア"), ("ireland", "アイルランド"), ("israel", "イスラエル"),
    ("italy", "イタリア"), ("jakarta", "ジャカルタ"), ("janeiro", "ジャネイロ"), ("java", "ジャバ"),
    ("jerusalem", "エルサレム"), ("joseph", "ジョセフ"), ("julia", "ジュリア"), ("kobe", "コーベ"),
    ("kong", "コン"), ("korea", "コリア"), ("kyoto", "キョート"), ("lisbon", "リスボン"),
    ("london", "ロンドン"), ("los", "ロス"), ("macau", "マカオ"), ("malaysia", "マレーシア"),
    ("manchester", "マンチェスター"), ("maria", "マリア"), ("martin", "マーティン"),
    ("mary", "メアリー"), ("matthew", "マシュー"), ("mazda", "マツダ"), ("melbourne", "メルボルン"),
    ("mercedes", "メルセデス"), ("mexico", "メキシコ"), ("michael", "マイケル"),
    ("milan", "ミラノ"), ("moscow", "モスクワ"), ("munich", "ミュンヘン"), ("naples", "ナポリ"),
    ("netherlands", "ネザーランド"), ("new", "ニュー"), ("nintendo", "ニンテンドー"),
    ("nissan", "ニッサン"), ("norway", "ノルウェー"), ("nvidia", "エヌビディア"),
    ("openai", "オープンエーアイ"), ("osaka", "オーサカ"), ("oslo", "オスロ"),
    ("oxford", "オックスフォード"), ("paris", "パリ"), ("peru", "ペルー"),
    ("philippines", "フィリピン"), ("pokemon", "ポケモン"), ("porsche", "ポルシェ"),
    ("portugal", "ポルトガル"), ("prague", "プラハ"), ("renault", "ルノー"), ("rome", "ローマ"),
    ("russia", "ロシア"), ("samsung", "サムスン"), ("samuel", "サミュエル"), ("sarah", "サラ"),
    ("seoul", "ソウル"), ("shanghai", "シャンハイ"), ("shenzhen", "シンセン"),
    ("simon", "サイモン"), ("singapore", "シンガポール"), ("sony", "ソニー"),
    ("spotify", "スポティファイ"), ("steven", "スティーブン"), ("suzuki", "スズキ"),
    ("sweden", "スウェーデン"), ("switzerland", "スイス"), ("texas", "テキサス"),
    ("tokyo", "トーキョー"), ("toronto", "トロント"), ("toyota", "トヨタ"), ("uber", "ウーバー"),
    ("ukraine", "ウクライナ"), ("venice", "ベニス"), ("vienna", "ウィーン"),
    ("vietnam", "ベトナム"), ("volkswagen", "フォルクスワーゲン"), ("warsaw", "ワルシャワ"),
    ("washington", "ワシントン"), ("wikipedia", "ウィキペディア"), ("william", "ウィリアム"),
    ("xiaomi", "シャオミ"), ("yahoo", "ヤフー"), ("yamaha", "ヤマハ"), ("youtube", "ユーチューブ"),
    ("zurich", "チューリッヒ"),
];

/// The usual kana of the name `written`.
pub fn usual(written: &str) -> Option<&'static str> {
    let named = |(name, _): &&(&str, &str)| written.eq_ignore_ascii_case(name);
    USUAL.iter().find(named).map(|(_, kana)| *kana)
}

/// `english`, a word in the English reader's phonemes, in kana.
pub fn kana(english: &str) -> String {
    let (said, weak): (Vec<char>, Vec<bool>) = (english.chars())
        .filter(|c| !"ˈˌː".contains(*c))
        .map(|c| match c {
            'T' | 'ɾ' | 'ʔ' => ('t', false),
            'ᵊ' => ('ə', true),
            _ => (c, false),
        })
        .unzip();
    let at = |i: usize| said.get(i).copied().unwrap_or(' ');
    let vowel = |i: usize| VOWELS.iter().find(|(v, ..)| *v == at(i));
    let row = |of: &str| ROWS.iter().find(|(c, _)| *c == of).map(|(_, row)| row);
    let (mut out, mut i) = (String::new(), 0);
    while i < said.len() {
        // the consonant before the vowel
        let mut onset = String::new();
        if vowel(i).is_none() {
            onset.push(at(i));
            i += 1;
            if onset == "h" && at(i) == 'w' {
                onset.push('w');
                i += 1;
            }
        }
        let palatal = at(i) == 'j' && vowel(i + 1).is_some() && "pbvtdkɡfhmnl".contains(&onset);
        let palatal = palatal && !onset.is_empty();
        i += usize::from(palatal);
        let Some(&(v, column, tail)) = vowel(i) else {
            let shut = onset.chars().next().unwrap_or(' ');
            out += match shut {
                't' if at(i) == 's' => {
                    i += 1;
                    "ツ"
                }
                't' if at(i) == 'w' => "ツ",
                't' => "ト",
                'd' if at(i) == 'z' => "",
                'd' => "ド",
                'ʧ' => "チ",
                'ʤ' | 'ʒ' => "ジ",
                'n' => "ン",
                'm' if "pb".contains(at(i)) => "ン",
                'ŋ' if "kɡt".contains(at(i)) => "ン",
                'ŋ' => "ング",
                'h' | 'j' => "",
                _ => row(&onset).map_or("", |row| row[2]),
            };
            continue;
        };
        let before = i.checked_sub(2).map_or(' ', at);
        i += 1;
        // an r of the vowel's own
        let coloured = at(i) == 'ɹ' && vowel(i + 1).is_none();
        let (column, tail) = match v {
            'ə' | 'ɜ' | 'ɑ' | 'ɒ' if coloured => (0, "ー"),
            'ɔ' | 'O' if coloured => (4, "ー"),
            _ if coloured => (column, "ア"),
            'ə' if at(i) == 'n'
                && (weak[i - 1] || !onset.is_empty() && "ʃʒʧʤtds".contains(&onset)) =>
            {
                (4, "")
            }
            'ə' if weak[i - 1] => (2, ""),
            'ɑ' if onset.ends_with('w') => (0, ""),
            _ => (column, tail),
        };
        i += usize::from(coloured);
        let small = ["ャ", "", "ュ", "ェ", "ョ"][column];
        if palatal {
            // (デュ, テュ)
            let first = match onset.as_str() {
                "t" => "テ",
                "d" => "デ",
                "f" => "フ",
                _ => row(&onset).map_or("", |row| row[1]),
            };
            out += first;
            out += small;
        } else if v == 'æ' && matches!(onset.as_str(), "k" | "ɡ") {
            out += if onset == "k" { "キャ" } else { "ギャ" };
        } else if onset == "w" && column == 1 && "tkɡs".contains(before) {
            out += "イ";
        } else if v == 'ə' && column == 2 && matches!(onset.as_str(), "t" | "d") {
            out += if onset == "t" { "ト" } else { "ド" };
        } else {
            out += row(&onset).map_or("", |row| row[column]);
        }
        out += tail;
        // a stop that shuts the word after a short vowel
        let ends = at(i + 1) == ' ' || at(i + 1) == 's' && at(i + 2) == ' ';
        let ends = ends || at(i + 1) == 'ə' && at(i + 2) == 'l';
        if tail.is_empty() && !"əɐ".contains(v) && "ptkʧ".contains(at(i)) && ends {
            out.push('ッ');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{USUAL, kana, usual};

    #[test]
    fn a_name_is_said_as_a_loan_word() {
        for (english, japanese) in [
            ("pˈiTəɹ", "ピーター"),
            ("twˈɪTəɹ", "ツイター"),
            ("ˈæpᵊl", "アップル"),
            ("vˈɪʒən", "ビジョン"),
            ("tˌɪktˈɑk", "ティクトック"),
            ("nˈɛtflˌɪks", "ネトフリックス"),
            ("bˈɔstən", "ボーストン"),
            ("wˈɔʃɪŋtən", "ウォーシントン"),
            ("njˈu", "ニュー"),
            ("sˈɪŋəpˌɔɹ", "シンガポー"),
        ] {
            assert_eq!(kana(english), japanese, "{english}");
        }
    }
    #[test]
    fn a_name_known_by_another_kana_is_said_by_it() {
        assert_eq!(usual("LONDON"), Some("ロンドン"));
        assert_eq!(usual("Londoner"), None);
        assert!(USUAL.is_sorted_by(|a, b| a.0 < b.0));
    }
}
