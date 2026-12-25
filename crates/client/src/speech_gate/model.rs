//! Small local speech classifier. No network calls or persistent state.
const N: usize = 8192;
type Scores = [f32; 5];
/// Hash word, boundary, subword and turn-context features into fixed memory.
fn features(prev: &str, x: &str) -> Vec<(usize, f32)> {
    let mut v = Vec::with_capacity(160);
    let mut add = |tag: u32, s: &[u8], weight| {
        let h = s
            .iter()
            .fold(tag, |a, b| (a ^ *b as u32).wrapping_mul(16777619));
        v.push((h as usize % N, weight))
    };
    let s = x.to_lowercase();
    let w: Vec<_> = s
        .split_whitespace()
        .map(|a| a.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|a| !a.is_empty())
        .collect();
    let has = !prev.is_empty();
    // Context is weak evidence. Many independent remarks follow a task.
    add(1 + has as u32, b"context", 0.34);
    let previous = prev.to_lowercase();
    if w.iter()
        .any(|a| a.len() > 4 && previous.split_whitespace().any(|b| b == *a))
    {
        add(30, b"shared", 0.5)
    }
    let literal = matches!(w.first(), Some(&"type" | &"write" | &"dictate"));
    let has_word = |list: &[&str]| w.iter().any(|a| list.contains(a));
    if !literal
        && has_word(&[
            "stop", "don't", "cancel", "abort", "forget", "scratch", "hold", "never",
        ])
    {
        add(31, b"interrupt", 3.)
    }
    if has_word(&[
        "open", "search", "show", "type", "start", "scroll", "find", "click", "launch", "write",
        "switch", "pull", "look", "bring", "change", "locate", "check", "get",
    ]) {
        add(32, b"action", 2.)
    }
    if has_word(&[
        "actually",
        "only",
        "instead",
        "other",
        "earlier",
        "cheaper",
        "same",
        "another",
        "sort",
        "rather",
        "filter",
        "different",
        "closer",
        "smaller",
        "next",
        "also",
        "more",
    ]) {
        add(33, b"refine", 1.7)
    }
    if matches!(
        w.last(),
        Some(
            &"the"
                | &"a"
                | &"to"
                | &"my"
                | &"an"
                | &"for"
                | &"with"
                | &"if"
                | &"that"
                | &"on"
                | &"in"
                | &"could"
                | &"near"
                | &"from"
                | &"of"
        )
    ) || w.len() == 1
    {
        add(34, b"fragment", 2.5)
    }
    if has_word(&["i", "my", "i'm", "we", "our", "we're", "myself", "i've"]) {
        add(35, b"personal", 1.)
    }
    if s.contains("you ") || s.contains("please") {
        add(36, b"direct", 1.)
    }

    add(4, b"bias", 0.5);
    add(10 + w.len().min(7) as u32, b"length", 0.8);
    for (i, a) in w.iter().enumerate() {
        add(21, a.as_bytes(), 1.);
        if i == 0 {
            add(22, a.as_bytes(), 1.4)
        }
        if i + 1 == w.len() {
            add(23, a.as_bytes(), 1.6)
        }
        for tri in a.as_bytes().windows(3) {
            add(24, tri, 0.38)
        }
        if i > 0 {
            add(25, format!("{} {a}", w[i - 1]).as_bytes(), 0.8)
        }
    }
    let norm = v.iter().map(|(_, a)| a * a).sum::<f32>().sqrt();
    for (_, a) in &mut v {
        *a /= norm
    }
    v
}
/// A 160 KiB multiclass linear classifier, with bounded inference per event.
pub struct Model(Vec<Scores>);
impl Model {
    fn score(&self, v: &[(usize, f32)]) -> Scores {
        let mut result = [0.; 5];
        for &(i, x) in v {
            for (r, w) in result.iter_mut().zip(self.0[i]) {
                *r += x * w
            }
        }
        result
    }
    /// Fit once at helper startup from the fixed synthetic corpus. Never train on user speech.
    pub fn train() -> Self {
        let mut model = Self(vec![[0.; 5]; N]);
        let rows: Vec<_> = include_str!("examples.txt")
            .lines()
            .map(|s| {
                let (a, b, c) = parse(s);
                (a, features(b, c))
            })
            .collect();
        for epoch in 0..24 {
            for n in 0..rows.len() {
                let (y, v) = &rows[(n * 37 + epoch) % rows.len()];
                let exp = model.score(v).map(f32::exp);
                let total = exp.iter().sum::<f32>();
                for &(i, x) in v {
                    for (j, w) in model.0[i].iter_mut().enumerate() {
                        *w += 0.6 * x * (if *y == j { 1. } else { 0. } - exp[j] / total);
                    }
                }
            }
        }
        model
    }
    /// A/B request or refinement, C aside, D unfinished, E interruption.
    /// The caller only uses A/B as evidence for a speculative preview.
    pub fn predict(&self, p: &str, x: &str) -> char {
        if p.len() > 1024 || x.len() > 1024 {
            return '?';
        }
        let logits = self.score(&features(p, x));
        (b'A'
            + (0..5)
                .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
                .unwrap() as u8) as char
    }
}
fn parse(line: &str) -> (usize, &str, &str) {
    let mut it = line.split('|');
    (
        (it.next().unwrap().as_bytes()[0] - b'A') as usize,
        it.next().unwrap(),
        it.next().unwrap(),
    )
}
