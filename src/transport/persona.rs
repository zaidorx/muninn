//! Persona override: leading-token detection + per-device sticky session.
//!
//! When an incoming voice transcript opens with a persona token (after an
//! optional greeting like "hey" / "hola" / "oye"), the catalog returns an
//! `ActivePersona { voice, system_prompt }` which:
//!
//! - overrides the TTS voice for the reply, AND
//! - is injected as a per-turn addendum to the LLM system prompt.
//!
//! The chosen persona "sticks" per-device for `ttl_seconds` after the most
//! recent turn — subsequent utterances on the same device keep the persona
//! even without re-invoking it. Explicit invocation of a different persona
//! replaces the session. After TTL expiry, the per-user default `tts_voice`
//! takes over again with no addendum.
//!
//! Keyed per-device (not per-user) by design (Option B): "Hey Butler" in
//! the basement → whoever speaks in the basement next stays Butler until
//! the pause expires it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Deserialize;
use tokio::sync::RwLock;
use tracing::debug;

/// Greeting tokens stripped from the head of an utterance before matching.
const GREETING_TOKENS: &[&str] = &[
    // English
    "hey", "hi", "hello", "ok", "okay", "yo",
    // STT mis-hears of "hey" (Whisper renders "Hey Santa" as "Hei/Hej Santa").
    // Kept in sync with voice-hub gate.py PERSONA_GREETINGS — both matchers
    // must strip the same set or the persona resolves on one side only.
    "hei", "hej", "eh", "he",
    // Spanish
    "hola", "oye", "ey",
    // STT-style filler / mis-hears — Whisper sometimes prepends these
    // in place of a real greeting word ("A Yarvis" → strip "a" → "yarvis").
    "a", "ah", "say", "uh", "um",
];

/// Reduce a word to an accent-tolerant form for fuzzy persona matching.
///
/// Bilingual STT (Whisper) spells the same sound multiple ways under
/// Cuban accent + English mix:
///   - j / y / ll → 'y' (Cuban Spanish j is /j/ like English y)
///   - h silent in Spanish → drop
///   - v ≡ b
///   - c-before-i/e ≡ s ≡ z
///   - apostrophes are Whisper artifact ("Yarby's" for "Yarbis")
///   - trailing s is plural/possessive noise
///
/// Round-trips that pair up:
///   butler → yarbi   ≡   yarvis → yarbi   ≡   yarby's → yarby (Levenshtein 1)
fn bilingual_normalize(word: &str) -> String {
    let mut s: String = word
        .to_lowercase()
        .chars()
        .filter(|&c| c != '\'')
        .collect();
    // Multi-char fold first (ll → y), then single-char folds.
    s = s.replace("ll", "y").replace('h', "");
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let folded = match c {
            'j' | 'y' => 'y',
            'v' | 'b' => 'b',
            'z' => 's',
            'c' => {
                // c before e/i softens to s; other c stays
                let next = chars.get(i + 1).copied().unwrap_or(' ');
                if next == 'e' || next == 'i' { 's' } else { 'c' }
            }
            other => other,
        };
        out.push(folded);
    }
    // Drop trailing s (plural/possessive noise) for words longer than 3 chars.
    if out.len() > 3 && out.ends_with('s') {
        out.pop();
    }
    out
}

/// Standard DP edit distance with early-exit when row min exceeds cap.
/// Returns cap+1 to signal "exceeded" without computing further.
fn levenshtein_capped(a: &str, b: &str, cap: usize) -> usize {
    let a_bytes: Vec<char> = a.chars().collect();
    let b_bytes: Vec<char> = b.chars().collect();
    if (a_bytes.len() as isize - b_bytes.len() as isize).unsigned_abs() > cap {
        return cap + 1;
    }
    if a_bytes == b_bytes {
        return 0;
    }
    // Make `a` the longer one so we iterate by it.
    let (a_bytes, b_bytes) = if a_bytes.len() < b_bytes.len() {
        (b_bytes, a_bytes)
    } else {
        (a_bytes, b_bytes)
    };
    let mut prev: Vec<usize> = (0..=b_bytes.len()).collect();
    let mut curr = vec![0usize; b_bytes.len() + 1];
    for (i, &ca) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_bytes.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            curr[j + 1] = (curr[j] + 1)
                .min(prev[j + 1] + 1)
                .min(prev[j] + cost);
        }
        if *curr.iter().min().unwrap() > cap {
            return cap + 1;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_bytes.len()]
}

/// How many edits we'll forgive in a fuzzy persona match.
///
/// Short tokens (kai, dj) are exact-only — fuzzy on 3-letter words
/// invites collisions with everyday speech (kai vs guy/ai/high).
fn fuzzy_threshold(token_len: usize) -> usize {
    match token_len {
        0..=3 => 0,
        4..=5 => 1,
        _ => 2,
    }
}

/// One persona entry from `[[persona_voices]]`.
#[derive(Debug, Clone, Deserialize)]
pub struct PersonaVoiceConfig {
    /// Invocation tokens that trigger this persona. Each may be one word
    /// ("butler") or multi-word ("grand orator") — multi-word matches win
    /// over single-word matches when both could apply.
    pub tokens: Vec<String>,
    /// Friendly voice name passed to voice-server `/speak`.
    pub voice: String,
    /// Per-language overrides for `voice` (e.g. `{ es = "santa-es" }`).
    /// Matched against the BCP-47 `lang` hint on the incoming event.
    #[serde(default)]
    pub voice_by_lang: HashMap<String, String>,
    /// Addendum appended to Kai's base system prompt for the turn(s)
    /// this persona is active. Empty string = no addendum (treat as
    /// "default Kai personality with just a different voice").
    #[serde(default)]
    pub system_prompt: String,
}

/// Compiled catalog with fast lookup tables.
pub struct PersonaCatalog {
    entries: Vec<PersonaVoiceConfig>,
    /// Single-word token → entry index.
    single_word: HashMap<String, usize>,
    /// Multi-word tokens, longest first, so we match the most specific.
    multi_word: Vec<(Vec<String>, usize)>,
}

impl PersonaCatalog {
    pub fn new(entries: Vec<PersonaVoiceConfig>) -> Self {
        let mut single_word: HashMap<String, usize> = HashMap::new();
        let mut multi_word: Vec<(Vec<String>, usize)> = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            for tok in &entry.tokens {
                let parts: Vec<String> = tok
                    .split_whitespace()
                    .map(|p| p.to_lowercase())
                    .collect();
                match parts.len() {
                    0 => {}
                    1 => {
                        single_word.insert(parts.into_iter().next().unwrap(), i);
                    }
                    _ => multi_word.push((parts, i)),
                }
            }
        }
        // Longest multi-word patterns first (so "grand orator" wins over a
        // hypothetical "orator" entry, etc).
        multi_word.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
        Self { entries, single_word, multi_word }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Match the leading tokens against the catalog. Returns the entry
    /// index if found.
    ///
    /// Match precedence:
    /// 1. Exact (multi-word then single-word).
    /// 2. Bilingual-normalized exact — folds j/y, v/b, z/s, drops h
    ///    and apostrophes so "yarvis"/"butler"/"yarby's" co-match.
    /// 3. Bilingual-normalized Levenshtein within length-aware threshold
    ///    — catches "yarbys"/"jervis"-style variants Whisper produces
    ///    under Cuban accent + room noise.
    ///
    /// Same algorithm as voice-hub's `gate.py::is_persona_invocation` so
    /// the two services agree on which utterances are persona-addressed.
    fn match_leading(&self, words: &[String]) -> Option<usize> {
        // Stage 1 — exact (multi-word first, then single-word).
        for (parts, idx) in &self.multi_word {
            if words.len() >= parts.len()
                && parts.iter().zip(words.iter()).all(|(a, b)| a == b)
            {
                return Some(*idx);
            }
        }
        if let Some(w) = words.first() {
            if let Some(&idx) = self.single_word.get(w) {
                return Some(idx);
            }
        }

        if words.is_empty() {
            return None;
        }

        // Stages 2 + 3 — bilingual normalization with optional fuzzy.
        // Multi-word entries: normalized exact only (cumulative fuzzy
        // would blur the catalog). Single-word: normalized exact OR
        // capped Levenshtein on the leading normalized word.
        let norm_words: Vec<String> = words
            .iter()
            .take(2)
            .map(|w| bilingual_normalize(w))
            .collect();

        // Multi-word normalized exact.
        for (parts, idx) in &self.multi_word {
            if parts.len() > norm_words.len() {
                continue;
            }
            let norm_parts: Vec<String> = parts.iter().map(|p| bilingual_normalize(p)).collect();
            if norm_parts
                .iter()
                .zip(norm_words.iter())
                .all(|(a, b)| a == b)
            {
                return Some(*idx);
            }
        }

        // Single-word normalized exact + fuzzy.
        let lead = &norm_words[0];
        for (tok, &idx) in &self.single_word {
            let norm_tok = bilingual_normalize(tok);
            if norm_tok == *lead {
                return Some(idx);
            }
            let thr = fuzzy_threshold(norm_tok.len());
            if thr > 0 && levenshtein_capped(&norm_tok, lead, thr) <= thr {
                return Some(idx);
            }
        }

        None
    }

    fn entry(&self, idx: usize) -> &PersonaVoiceConfig {
        &self.entries[idx]
    }
}

/// Resolved persona for the current turn.
#[derive(Debug, Clone)]
pub struct ActivePersona {
    pub voice: String,
    pub system_prompt: String,
    /// Per-language voice overrides carried from the catalog entry, so the
    /// reply path can re-pick the voice once the reply's actual language is
    /// known (the LLM declares it via the voice JSON contract). Empty for
    /// single-voice personas.
    pub voice_by_lang: HashMap<String, String>,
}

impl ActivePersona {
    /// Voice name for a reply in `lang`, honoring per-language overrides.
    /// Falls back to the base `voice` when the language is unknown or has no
    /// override. BCP-47 region is stripped (`es-MX` → `es`).
    pub fn voice_for_lang(&self, lang: Option<&str>) -> String {
        if let Some(l) = lang {
            let key = l.split('-').next().unwrap_or(l).to_lowercase();
            if let Some(v) = self.voice_by_lang.get(&key) {
                return v.clone();
            }
        }
        self.voice.clone()
    }

    /// True when this persona has language-specific voices — the signal to
    /// request the JSON-language contract on its spoken replies.
    pub fn is_multilingual(&self) -> bool {
        !self.voice_by_lang.is_empty()
    }
}

/// Per-device session store. Keys are device_ids (so a persona "lives in
/// the room" for the TTL, not on a specific speaker).
pub struct PersonaSessions {
    state: RwLock<HashMap<String, (ActivePersona, Instant)>>,
    ttl: Duration,
}

impl PersonaSessions {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            state: RwLock::new(HashMap::new()),
            ttl: Duration::from_secs(ttl_secs),
        }
    }

    /// Tokenize a transcript: lowercase + split on non-alnum (keeps
    /// apostrophes inside contractions like `don't`).
    fn tokenize(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect()
    }

    /// Strip a single leading greeting token if present.
    fn strip_greeting(words: &[String]) -> &[String] {
        match words.first() {
            Some(first) if GREETING_TOKENS.iter().any(|g| *g == first) => &words[1..],
            _ => words,
        }
    }

    /// Pick the voice name from a persona entry, honoring per-language
    /// overrides.
    fn pick_voice(entry: &PersonaVoiceConfig, lang: Option<&str>) -> String {
        if let Some(l) = lang {
            let key = l.split('-').next().unwrap_or(l).to_lowercase();
            if let Some(v) = entry.voice_by_lang.get(&key) {
                return v.clone();
            }
        }
        entry.voice.clone()
    }

    /// Resolve persona for an incoming utterance.
    ///
    /// Order of precedence:
    /// 1. Explicit invocation at the leading position → set/replace session.
    /// 2. No invocation + existing session within TTL → refresh + reuse.
    /// 3. No invocation + expired/no session → return None (per-user default).
    pub async fn resolve(
        &self,
        device_id: &str,
        transcript: &str,
        lang: Option<&str>,
        catalog: &PersonaCatalog,
    ) -> Option<ActivePersona> {
        let words = Self::tokenize(transcript);
        let stripped = Self::strip_greeting(&words);
        let now = Instant::now();

        if let Some(idx) = catalog.match_leading(stripped) {
            let entry = catalog.entry(idx);
            let voice = Self::pick_voice(entry, lang);
            let persona = ActivePersona {
                voice: voice.clone(),
                system_prompt: entry.system_prompt.clone(),
                voice_by_lang: entry.voice_by_lang.clone(),
            };
            self.state.write().await.insert(
                device_id.to_string(),
                (persona.clone(), now),
            );
            debug!(
                "[persona] device={} explicit invocation tokens={:?} → voice={}",
                device_id, entry.tokens, voice
            );
            return Some(persona);
        }

        // No invocation — check existing session.
        let mut state = self.state.write().await;
        if let Some((persona, ts)) = state.get(device_id) {
            if now.duration_since(*ts) < self.ttl {
                let persona = persona.clone();
                state.insert(device_id.to_string(), (persona.clone(), now));
                debug!("[persona] device={} session refresh → {}", device_id, persona.voice);
                return Some(persona);
            }
            state.remove(device_id);
            debug!("[persona] device={} session expired", device_id);
        }
        None
    }

    /// Read-only lookup of the current persona for a device (e.g. at
    /// reply time when deciding which voice to pass to /speak). Does
    /// NOT refresh the timestamp.
    pub async fn current(&self, device_id: &str) -> Option<ActivePersona> {
        let now = Instant::now();
        let state = self.state.read().await;
        state.get(device_id).and_then(|(p, ts)| {
            (now.duration_since(*ts) < self.ttl).then(|| p.clone())
        })
    }
}

/// Convenience: package both pieces together (used by VoiceTransport).
/// `Clone` shares state through `Arc` — cloning hands out new handles to
/// the same catalog + session store, not deep copies.
#[derive(Clone)]
pub struct PersonaRouter {
    pub catalog: Arc<PersonaCatalog>,
    pub sessions: Arc<PersonaSessions>,
}

impl PersonaRouter {
    pub fn new(entries: Vec<PersonaVoiceConfig>, ttl_secs: u64) -> Self {
        Self {
            catalog: Arc::new(PersonaCatalog::new(entries)),
            sessions: Arc::new(PersonaSessions::new(ttl_secs)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_persona_voice_for_lang() {
        let p = ActivePersona {
            voice: "santa".into(),
            system_prompt: "be santa".into(),
            voice_by_lang: HashMap::from([("es".into(), "santa-es".into())]),
        };
        assert!(p.is_multilingual());
        assert_eq!(p.voice_for_lang(Some("es")), "santa-es"); // override
        assert_eq!(p.voice_for_lang(Some("es-MX")), "santa-es"); // region stripped
        assert_eq!(p.voice_for_lang(Some("en")), "santa"); // no override → base
        assert_eq!(p.voice_for_lang(None), "santa"); // unknown → base

        let mono = ActivePersona {
            voice: "butler".into(),
            system_prompt: "be butler".into(),
            voice_by_lang: HashMap::new(),
        };
        assert!(!mono.is_multilingual());
        assert_eq!(mono.voice_for_lang(Some("es")), "butler");
    }

    fn catalog() -> PersonaCatalog {
        PersonaCatalog::new(vec![
            PersonaVoiceConfig {
                tokens: vec!["butler".into()],
                voice: "butler".into(),
                voice_by_lang: HashMap::new(),
                system_prompt: "be butler".into(),
            },
            PersonaVoiceConfig {
                tokens: vec!["orator".into(), "grand orator".into()],
                voice: "narrator-es".into(),
                voice_by_lang: HashMap::new(),
                system_prompt: "be orator".into(),
            },
            PersonaVoiceConfig {
                tokens: vec!["santa".into()],
                voice: "santa".into(),
                voice_by_lang: HashMap::from([("es".into(), "santa-es".into())]),
                system_prompt: "be santa".into(),
            },
        ])
    }

    #[tokio::test]
    async fn detects_leading_token() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        let p = s.resolve("d1", "Hey Butler what's the time", None, &cat).await.unwrap();
        assert_eq!(p.voice, "butler");
    }

    #[tokio::test]
    async fn detects_multi_word_token() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        let p = s.resolve("d1", "Oye Grand Orator dime algo", Some("es"), &cat).await.unwrap();
        assert_eq!(p.voice, "narrator-es");
    }

    #[tokio::test]
    async fn applies_lang_override() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        let p = s.resolve("d1", "Hola Santa", Some("es"), &cat).await.unwrap();
        assert_eq!(p.voice, "santa-es");
        let p = s.resolve("d2", "Hey Santa", Some("en"), &cat).await.unwrap();
        assert_eq!(p.voice, "santa");
    }

    #[tokio::test]
    async fn strips_stt_mishear_greeting() {
        // Whisper renders "Hey Santa" as "Hei Santa"; must still resolve santa
        // (parity with voice-hub gate.py PERSONA_GREETINGS).
        let cat = catalog();
        let s = PersonaSessions::new(60);
        let p = s.resolve("d1", "Hei Santa", Some("en"), &cat).await.unwrap();
        assert_eq!(p.voice, "santa");
        let p = s.resolve("d2", "Hej Santa", None, &cat).await.unwrap();
        assert_eq!(p.voice, "santa");
    }

    #[tokio::test]
    async fn no_token_no_session_returns_none() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        assert!(s.resolve("d1", "what's the weather", None, &cat).await.is_none());
    }

    #[tokio::test]
    async fn session_sticks_across_turns() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        s.resolve("d1", "Hey Butler", None, &cat).await.unwrap();
        let p = s.resolve("d1", "what's the temperature", None, &cat).await.unwrap();
        assert_eq!(p.voice, "butler");
    }

    #[tokio::test]
    async fn switching_persona_replaces_session() {
        let cat = catalog();
        let s = PersonaSessions::new(60);
        s.resolve("d1", "Hey Butler", None, &cat).await.unwrap();
        let p = s.resolve("d1", "Hey Santa", None, &cat).await.unwrap();
        assert_eq!(p.voice, "santa");
    }

    #[tokio::test]
    async fn ttl_expires_session() {
        let cat = catalog();
        let s = PersonaSessions::new(0);  // immediate expiry
        s.resolve("d1", "Hey Butler", None, &cat).await.unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert!(s.resolve("d1", "what's the time", None, &cat).await.is_none());
    }

    // ── Fuzzy matching tests (mirrors voice-hub's gate.py) ──────────

    // Catalog with a token ("javier") that carries the j/y + v/b folds, so the
    // bilingual fuzzy matcher is actually exercised. javier → normalize → "yabier".
    fn fuzzy_catalog() -> PersonaCatalog {
        PersonaCatalog::new(vec![PersonaVoiceConfig {
            tokens: vec!["javier".into()],
            voice: "narrator-es".into(),
            voice_by_lang: HashMap::new(),
            system_prompt: "be a narrator".into(),
        }])
    }

    #[tokio::test]
    async fn fuzzy_matches_cuban_accent_variants() {
        let cat = fuzzy_catalog();
        let s = PersonaSessions::new(60);
        // Cuban Spanish j→y, v→b produce these mishears for "javier":
        for tr in [
            "Hey Yavier, what time is it?",
            "Hey Yabier, what time is it?",
            "Hey Yabier's, what time is it?",
            "Hey Habier, what time is it?",
        ] {
            let p = s.resolve("d1", tr, None, &cat).await
                .unwrap_or_else(|| panic!("expected javier match on: {tr}"));
            assert_eq!(p.voice, "narrator-es", "transcript: {tr}");
        }
    }

    #[tokio::test]
    async fn fuzzy_strips_a_as_greeting() {
        let cat = fuzzy_catalog();
        let s = PersonaSessions::new(60);
        // Whisper sometimes hears "Hey" as "A"
        let p = s.resolve("d1", "A Yavier.", None, &cat).await
            .expect("expected javier match on 'A Yavier.'");
        assert_eq!(p.voice, "narrator-es");
    }

    #[tokio::test]
    async fn fuzzy_rejects_short_collisions() {
        // 'kai' is 3 chars → fuzzy disabled. Common 3-letter words must
        // NOT trigger a kai match.
        let cat = PersonaCatalog::new(vec![PersonaVoiceConfig {
            tokens: vec!["kai".into()],
            voice: "kai-heart".into(),
            voice_by_lang: HashMap::new(),
            system_prompt: "".into(),
        }]);
        let s = PersonaSessions::new(60);
        for tr in ["AI is interesting", "Guy walked in", "High noon"] {
            assert!(
                s.resolve("d1", tr, None, &cat).await.is_none(),
                "false positive on: {tr}"
            );
        }
        // Exact still works.
        assert!(s.resolve("d2", "Hey Kai", None, &cat).await.is_some());
    }

    #[tokio::test]
    async fn bilingual_normalize_round_trips() {
        assert_eq!(bilingual_normalize("javier"), "yabier");
        assert_eq!(bilingual_normalize("yavier"), "yabier");
        assert_eq!(bilingual_normalize("yabier's"), "yabier");
        assert_eq!(bilingual_normalize("habier"), "abier");
        assert_eq!(bilingual_normalize("kai"), "kai");
        assert_eq!(bilingual_normalize("guy"), "guy");
    }

    #[test]
    fn levenshtein_basic() {
        assert_eq!(levenshtein_capped("kitten", "sitting", 3), 3);
        assert_eq!(levenshtein_capped("yarbi", "yarby", 2), 1);
        assert_eq!(levenshtein_capped("yarbi", "yerbi", 2), 1);
        // Cap exit
        assert!(levenshtein_capped("apple", "banana", 1) > 1);
    }
}
