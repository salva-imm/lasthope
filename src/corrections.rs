//! `corrections.txt`: words the ears keep mishearing, fixed in every
//! transcript before spoken commands and the model see it.
//!
//! One rule per line, `misheard => meant`; `#` starts a comment. Matching is
//! on whole words and ignores case; a rule may span several words
//! ("twinned edition => second edition"). Longer rules win over shorter ones
//! that start at the same word. The file is read again whenever it changes,
//! so a rule added while she runs applies to the next thing heard.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::SystemTime;

/// One rule: the misheard words (lowercase) and their replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Rule {
    from: Vec<String>,
    to: String,
}

pub struct Corrections {
    path: PathBuf,
    /// The rules, and the file's modification time when they were read.
    cache: Mutex<(Option<SystemTime>, Vec<Rule>)>,
}

impl Corrections {
    pub fn new(path: PathBuf) -> Self {
        Self { path, cache: Mutex::new((None, Vec::new())) }
    }

    /// `text` with every rule applied; unchanged when the file is missing.
    pub fn apply(&self, text: &str) -> String {
        let mtime = std::fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        let mut cache = self.cache.lock().unwrap();
        if cache.0 != mtime {
            let rules = mtime
                .and_then(|_| std::fs::read_to_string(&self.path).ok())
                .map(|t| parse(&t))
                .unwrap_or_default();
            *cache = (mtime, rules);
        }
        apply_rules(&cache.1, text)
    }
}

fn parse(text: &str) -> Vec<Rule> {
    let mut rules: Vec<Rule> = text
        .lines()
        .map(|l| l.split_once('#').map_or(l, |(before, _)| before))
        .filter_map(|l| l.split_once("=>"))
        .filter_map(|(from, to)| {
            let from: Vec<String> = words(from).map(str::to_lowercase).collect();
            (!from.is_empty()).then(|| Rule { from, to: to.trim().to_string() })
        })
        .collect();
    // the longest rule first, so "twinned edition" beats "twinned"
    rules.sort_by_key(|r| std::cmp::Reverse(r.from.len()));
    rules
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_alphanumeric() || c == '\'')).filter(|w| !w.is_empty())
}

/// Replace whole-word matches, keeping everything between words (spaces,
/// punctuation) as it was.
fn apply_rules(rules: &[Rule], text: &str) -> String {
    if rules.is_empty() {
        return text.to_string();
    }
    // (start, end) byte spans of the words in `text`
    let mut spans = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        let in_word = c.is_alphanumeric() || c == '\'';
        match (in_word, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                spans.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    let lower: Vec<String> = spans.iter().map(|&(s, e)| text[s..e].to_lowercase()).collect();

    let mut out = String::with_capacity(text.len());
    let mut copied = 0; // bytes of `text` already handled
    let mut i = 0;
    while i < spans.len() {
        let hit = rules.iter().find(|r| {
            r.from.len() <= spans.len() - i && r.from.iter().zip(&lower[i..]).all(|(a, b)| a == b)
        });
        match hit {
            Some(rule) => {
                let end = spans[i + rule.from.len() - 1].1;
                out.push_str(&text[copied..spans[i].0]);
                out.push_str(&rule.to);
                copied = end;
                i += rule.from.len();
            }
            None => i += 1,
        }
    }
    if copied == 0 && out.is_empty() {
        return text.to_string();
    }
    out.push_str(&text[copied..]);
    // a rule that removed a word leaves two spaces
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fix(rules: &str, text: &str) -> String {
        apply_rules(&parse(rules), text)
    }

    #[test]
    fn whole_words_ignoring_case() {
        let rules = "# misheard => meant\nitalian => Ethereum\nIcerium => Ethereum\nvirgil => vigil  # often\n";
        assert_eq!(fix(rules, "The Italian Virtual Machine."), "The Ethereum Virtual Machine.");
        assert_eq!(fix(rules, "It is not ICERIUM, it is fine"), "It is not Ethereum, it is fine");
        assert_eq!(fix(rules, "Begin the virgil."), "Begin the vigil.");
        // not inside other words
        assert_eq!(fix(rules, "Italians and virgils"), "Italians and virgils");
    }

    #[test]
    fn several_words_and_the_longest_first() {
        let rules = "twinned => twin\ntwinned edition => second edition\nclose the right => close the rite";
        assert_eq!(fix(rules, "Mastering Ethereum Twinned Edition"), "Mastering Ethereum second edition");
        assert_eq!(fix(rules, "twinned stars"), "twin stars");
        assert_eq!(fix(rules, "Okay, close the right."), "Okay, close the rite.");
    }

    #[test]
    fn bad_lines_are_ignored() {
        assert!(parse("no arrow here\n => nothing\n\n# x => y\n").is_empty());
        assert_eq!(fix("", "unchanged text"), "unchanged text");
        // an empty replacement drops the word
        assert_eq!(fix("um =>", "so um the page"), "so the page");
    }

    #[test]
    fn read_again_when_the_file_changes() {
        let path = std::env::temp_dir().join(format!("lasthope-corrections-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let c = Corrections::new(path.clone());
        assert_eq!(c.apply("the italian machine"), "the italian machine");
        std::fs::write(&path, "italian => Ethereum\n").unwrap();
        assert_eq!(c.apply("the italian machine"), "the Ethereum machine");
        // a new mtime (filesystems may round to a second)
        std::thread::sleep(std::time::Duration::from_millis(1100));
        std::fs::write(&path, "machine => Virtual Machine\n").unwrap();
        assert_eq!(c.apply("the italian machine"), "the italian Virtual Machine");
        let _ = std::fs::remove_file(&path);
    }
}
