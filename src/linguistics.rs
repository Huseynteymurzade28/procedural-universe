//! Procedural alien languages: phonology, syllable structure and a Markov
//! phoneme transition table, all derived deterministically from a planet seed.

use crate::seed::{hash2, Planet, Rng, StarSystem};

const CONSONANT_POOL: [&str; 27] = [
    "t", "k", "n", "s", "m", "r", "l", "d", "p", "v", "h", "g", "b", "z", "sh", "th", "kh", "f",
    "y", "w", "q", "x", "ch", "zh", "ng", "j", "ts",
];
const VOWEL_POOL: [&str; 14] = [
    "a", "i", "u", "e", "o", "aa", "ae", "ai", "au", "ei", "ou", "ia", "uu", "oo",
];
const TEMPLATE_POOL: [&str; 8] = ["CV", "CVC", "V", "VC", "CCV", "CVV", "VCV", "CVCC"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    C,
    V,
}

#[derive(Clone, Debug)]
struct Template {
    slots: Vec<Slot>,
    weight: f32,
}

/// A generated language. Phonemes are indexed as `consonants ++ vowels`.
#[derive(Clone, Debug)]
pub struct Language {
    consonants: Vec<&'static str>,
    vowels: Vec<&'static str>,
    templates: Vec<Template>,
    /// `transitions[prev][next]`, with row `phonemes()` used as word start.
    transitions: Vec<Vec<f32>>,
    min_syllables: usize,
    max_syllables: usize,
    /// Probability of an apostrophe (glottal stop) between syllables.
    glottal: f64,
    /// Short function words reused in sentences (gives a grammatical feel).
    particles: Vec<String>,
    line_end: [&'static str; 2],
}

impl Language {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(hash2(seed, 0x1A46));

        // Inventories: earlier (more common) phonemes are favoured.
        let n_cons = 6 + rng.below(9);
        let n_vow = 3 + rng.below(5);
        let consonants = biased_subset(&mut rng, &CONSONANT_POOL, n_cons);
        let mut vowels = biased_subset(&mut rng, &VOWEL_POOL[1..], n_vow - 1);
        vowels.insert(0, VOWEL_POOL[0]);

        // Syllable templates: CV is universal, plus a language-specific mix.
        let mut templates = vec![Template { slots: parse_template("CV"), weight: rng.rangef(1.0, 3.0) }];
        for _ in 0..1 + rng.below(3) {
            let t = *rng.pick(&TEMPLATE_POOL[1..]);
            if templates.iter().all(|x| x.slots != parse_template(t)) {
                templates.push(Template { slots: parse_template(t), weight: rng.rangef(0.3, 1.5) });
            }
        }

        // Markov transitions with phonotactic gaps.
        let n = consonants.len() + vowels.len();
        let mut transitions = vec![vec![0.0f32; n]; n + 1];
        for (row_i, row) in transitions.iter_mut().enumerate() {
            for (col, w) in row.iter_mut().enumerate() {
                let same = row_i == col;
                *w = if same || rng.chance(0.22) { 0.0 } else { rng.f32() + 0.2 };
            }
        }

        let line_end = *rng.pick(&[[",", "."], [" -", "!"], [":", "."], [" /", " //"], ["...", "."]]);
        let mut lang = Language {
            consonants,
            vowels,
            templates,
            transitions,
            min_syllables: 1 + rng.below(2),
            max_syllables: 3 + rng.below(2),
            glottal: if rng.chance(0.4) { rng.range(0.05, 0.25) } else { 0.0 },
            particles: Vec::new(),
            line_end,
        };
        let mut prng = rng.fork(0x9A47);
        lang.particles = (0..4).map(|_| lang.raw_word(&mut prng, 1)).collect();
        lang
    }

    fn phonemes(&self) -> usize {
        self.consonants.len() + self.vowels.len()
    }

    fn phoneme(&self, i: usize) -> &'static str {
        if i < self.consonants.len() {
            self.consonants[i]
        } else {
            self.vowels[i - self.consonants.len()]
        }
    }

    /// Sample the next phoneme of class `slot` given the previous phoneme.
    fn next_phoneme(&self, rng: &mut Rng, prev: usize, slot: Slot) -> usize {
        let range = match slot {
            Slot::C => 0..self.consonants.len(),
            Slot::V => self.consonants.len()..self.phonemes(),
        };
        let row = &self.transitions[prev];
        let total: f32 = row[range.clone()].iter().sum();
        if total <= 0.0 {
            return range.start + rng.below(range.len());
        }
        let mut r = rng.f32() * total;
        for i in range.clone() {
            r -= row[i];
            if r <= 0.0 {
                return i;
            }
        }
        range.end - 1
    }

    fn liquid(&self, rng: &mut Rng) -> Option<usize> {
        let liquids: Vec<usize> = (0..self.consonants.len())
            .filter(|&i| matches!(self.consonants[i], "r" | "l" | "w" | "y" | "h"))
            .collect();
        (!liquids.is_empty()).then(|| liquids[rng.below(liquids.len())])
    }

    fn pick_template(&self, rng: &mut Rng) -> &Template {
        let total: f32 = self.templates.iter().map(|t| t.weight).sum();
        let mut r = rng.f32() * total;
        for t in &self.templates {
            r -= t.weight;
            if r <= 0.0 {
                return t;
            }
        }
        &self.templates[0]
    }

    fn raw_word(&self, rng: &mut Rng, syllables: usize) -> String {
        let mut out = String::new();
        let mut prev = self.phonemes(); // start row
        for s in 0..syllables {
            if s > 0 && rng.chance(self.glottal) {
                out.push('\'');
            }
            let template = self.pick_template(rng).slots.clone();
            for (i, &slot) in template.iter().enumerate() {
                let cluster = slot == Slot::C && i > 0 && template[i - 1] == Slot::C;
                let p = if cluster {
                    // Second consonant of a cluster must be a liquid/glide.
                    match self.liquid(rng) {
                        Some(p) => p,
                        None => continue,
                    }
                } else {
                    self.next_phoneme(rng, prev, slot)
                };
                out.push_str(self.phoneme(p));
                prev = p;
            }
        }
        collapse_runs(&out)
    }

    /// A pronounceable word with a syllable count typical for the language.
    pub fn word(&self, rng: &mut Rng) -> String {
        let span = self.max_syllables - self.min_syllables + 1;
        let syl = self.min_syllables + rng.below(span);
        let w = self.raw_word(rng, syl);
        if w.len() < 3 {
            w + &self.raw_word(rng, 1)
        } else {
            w
        }
    }

    /// A capitalised proper name.
    pub fn name(&self, rng: &mut Rng) -> String {
        let mut w = self.word(rng);
        if w.len() > 12 {
            let mut cut = 12;
            while !w.is_char_boundary(cut) {
                cut -= 1;
            }
            w.truncate(cut);
        }
        capitalize(&w)
    }

    /// One line of inscription mixing content words, particles and a name.
    fn sentence(&self, rng: &mut Rng, name: &str, end: &str) -> String {
        let n = 3 + rng.below(3);
        let name_at = rng.below(n);
        let mut words = Vec::with_capacity(n);
        for i in 0..n {
            if i == name_at {
                words.push(name.to_string());
            } else if rng.chance(0.3) {
                words.push(rng.pick(&self.particles).clone());
            } else {
                words.push(self.word(rng));
            }
        }
        let mut s = words.join(" ");
        if let Some(first) = s.get(0..1) {
            s.replace_range(0..1, &first.to_uppercase());
        }
        s + end
    }
}

/// Everything the HUD shows about a planet, in the natives' own tongue.
#[derive(Clone, Debug, Default)]
pub struct Lore {
    pub system_name: String,
    pub planet_name: String,
    pub regions: Vec<String>,
    pub inscription: [String; 2],
    pub designation: String,
}

pub fn lore_for(system: &StarSystem, planet: &Planet) -> Lore {
    let lang = Language::new(planet.seed);
    let mut rng = Rng::new(hash2(planet.seed, 0x10E));
    let system_name = lang.name(&mut rng);
    let planet_name = lang.name(&mut rng);
    let regions = (0..3).map(|_| lang.name(&mut rng)).collect();
    let inscription = [
        lang.sentence(&mut rng, &planet_name, lang.line_end[0]),
        lang.sentence(&mut rng, &system_name, lang.line_end[1]),
    ];
    let designation = format!("SYS-{:04X}-{}", (system.seed >> 48) as u16, roman(planet.index + 1));
    Lore { system_name, planet_name, regions, inscription, designation }
}

fn biased_subset(rng: &mut Rng, pool: &[&'static str], n: usize) -> Vec<&'static str> {
    let mut items: Vec<(f64, &'static str)> = pool
        .iter()
        .enumerate()
        .map(|(i, p)| (rng.f64() * (1.0 + i as f64 * 0.18), *p))
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    items.into_iter().take(n.min(pool.len())).map(|(_, p)| p).collect()
}

/// Collapse runs of three or more identical letters into two ("aaa" -> "aa").
fn collapse_runs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut run = (None, 0);
    for ch in s.chars() {
        run = if run.0 == Some(ch) { (run.0, run.1 + 1) } else { (Some(ch), 1) };
        if run.1 <= 2 {
            out.push(ch);
        }
    }
    out
}

fn parse_template(t: &str) -> Vec<Slot> {
    t.chars().map(|c| if c == 'C' { Slot::C } else { Slot::V }).collect()
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn roman(n: usize) -> &'static str {
    ["I", "II", "III", "IV", "V", "VI"].get(n - 1).copied().unwrap_or("?")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::Sector;

    #[test]
    fn lore_is_deterministic_and_ascii() {
        for x in 0..30 {
            if let Some(sys) = StarSystem::generate(1234, Sector::new(x, 0, 0)) {
                let a = lore_for(&sys, &sys.planets[0]);
                let b = lore_for(&sys, &sys.planets[0]);
                assert_eq!(a.planet_name, b.planet_name);
                assert_eq!(a.inscription, b.inscription);
                assert!(a.planet_name.len() >= 3);
                assert!(a.inscription.iter().all(|l| l.is_ascii()));
            }
        }
    }
}
