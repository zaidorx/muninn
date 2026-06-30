//! Credential scrubber — redacts common secret patterns from tool output
//! before it reaches the LLM continuation or the persistent messages table.
//!
//! Conservative: only fires when a known sensitive field name precedes a
//! value of plausible length. Designed to be cheap when nothing matches
//! (returns a borrowed `Cow`).

use std::borrow::Cow;

use once_cell::sync::Lazy;
use regex::Regex;

// `key=value` / `key: value` / `"key": "value"` form.
static KV_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?i)\b(api[_-]?key|api[_-]?secret|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|password|x-api-key|authorization)\b["']?\s*[:=]\s*["']?[A-Za-z0-9_\-./=+]{8,}"#,
    )
    .unwrap()
});

// Authorization header form: `Bearer <jwt>` / `Basic <b64>`.
static BEARER_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r#"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9_\-./=+]{16,}"#).unwrap()
});

// Bare JWT (e.g. Home Assistant long-lived access tokens) of the form
// `eyJ<base64url>.<base64url>.<base64url>`, with no preceding keyword or
// `Bearer` prefix. The Bearer rule above catches `Authorization: Bearer eyJ…`,
// but a token riding bare in a shell arg (`HA_TOKEN=eyJ…`, or a raw paste) is
// not — that's the gap that logged a live HA token in a replay capture. A
// 3-segment `eyJ…` string in a log is virtually always a credential, so redact
// it unconditionally.
static JWT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r#"eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}"#).unwrap()
});

/// Redact secret values found in `input`. Returns the original (borrowed) when
/// no pattern matches.
pub fn scrub(input: &str) -> Cow<'_, str> {
    let after_kv = KV_RE.replace_all(input, |caps: &regex::Captures<'_>| {
        format!("{}=<redacted>", &caps[1])
    });
    let after_bearer = BEARER_RE.replace_all(&after_kv, "$1 <redacted>");
    let after_jwt = JWT_RE.replace_all(&after_bearer, "<redacted-jwt>");
    if matches!(&after_kv, Cow::Borrowed(_))
        && matches!(&after_bearer, Cow::Borrowed(_))
        && matches!(&after_jwt, Cow::Borrowed(_))
    {
        Cow::Borrowed(input)
    } else {
        Cow::Owned(after_jwt.into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_match_borrows() {
        let s = "the basement lights are on";
        assert!(matches!(scrub(s), Cow::Borrowed(_)));
    }

    #[test]
    fn redacts_kv_forms() {
        let cases = [
            ("api_key=sk_live_abcdef1234", "api_key=<redacted>"),
            ("api-key: sk_live_abcdef1234", "api-key=<redacted>"),
            (r#""password": "hunter2_xyz""#, r#""password=<redacted>""#),
            ("AUTH_TOKEN=ghp_abcdef0123456789", "AUTH_TOKEN=<redacted>"),
        ];
        for (input, expected) in cases {
            assert_eq!(scrub(input).as_ref(), expected, "input: {input}");
        }
    }

    #[test]
    fn redacts_bearer() {
        let s = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig";
        let out = scrub(s);
        assert!(out.contains("Bearer <redacted>"), "got: {out}");
    }

    #[test]
    fn redacts_bare_jwt() {
        // A token riding bare in a shell arg — no `Bearer`, no keyword. This is
        // the gap that logged a live HA token in a replay capture.
        let s = r#"curl -H "HA_TOKEN=eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJhYmMxMjM0NTY3OCJ9.c2lnbmF0dXJlX2hlcmU" http://ha/api/"#;
        let out = scrub(s);
        assert!(out.contains("<redacted-jwt>"), "got: {out}");
        assert!(!out.contains("eyJhbGci"), "token leaked: {out}");
    }

    #[test]
    fn ignores_short_alphanumeric_after_keyword() {
        // "password is required" — value `is` is too short to match.
        let s = "password is required for login";
        assert_eq!(scrub(s).as_ref(), s);
    }

    #[test]
    fn ignores_prose_with_keyword() {
        let s = "the user changed their password yesterday";
        assert_eq!(scrub(s).as_ref(), s);
    }
}
