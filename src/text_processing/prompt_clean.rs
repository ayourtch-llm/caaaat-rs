//! `prompt_clean` — port of the helper in
//! `longcat_video/pipeline_longcat_video.py:55`. The Python is:
//!
//! ```python
//! def basic_clean(text):
//!     text = ftfy.fix_text(text)
//!     text = html.unescape(html.unescape(text))
//!     return text.strip()
//!
//! def whitespace_clean(text):
//!     text = re.sub(r"\s+", " ", text)
//!     text = text.strip()
//!     return text
//!
//! def prompt_clean(text):
//!     return whitespace_clean(basic_clean(text))
//! ```
//!
//! The avatar pipeline ships the identical helper, so this is the
//! single shared implementation.
//!
//! `ftfy.fix_text` repairs mojibake (UTF-8 that was double-decoded
//! through Latin-1, stray `Â` characters, smart-quote mis-encoding,
//! etc.). For inputs that are already valid UTF-8 with no encoding
//! damage — i.e. what a Rust `&str` arriving from `serde_json` or a
//! CLI argument typically is — `ftfy.fix_text` is a no-op modulo some
//! cosmetic normalizations. We skip the port here; if an ftfy-equivalent
//! becomes necessary we can plug in the `ftfy` Rust port or call out
//! to a Python sidecar. Flagged with TODO in case a prompt ever
//! triggers a visible difference.

/// Collapse any run of whitespace (per Python's `re.sub(r"\s+", " ", ...)`)
/// into a single ASCII space and trim. "Whitespace" matches Python's
/// `\s`: ASCII spaces/tabs/newlines plus Unicode `White_Space` chars.
fn whitespace_clean(text: &str) -> String {
    // Python's `\s` matches the Unicode `White_Space` property. `char::is_whitespace`
    // in Rust uses the same property, so this matches Python's behavior
    // (including NBSP U+00A0, ideographic space U+3000, etc.).
    let mut out = String::with_capacity(text.len());
    let mut in_ws = true; // leading whitespace -> dropped
    for c in text.chars() {
        if c.is_whitespace() {
            in_ws = true;
        } else {
            if !out.is_empty() && in_ws {
                out.push(' ');
            }
            out.push(c);
            in_ws = false;
        }
    }
    out
}

fn basic_clean(text: &str) -> String {
    // TODO: ftfy.fix_text. Unstandard inputs (Latin-1-double-decoded
    // mojibake, etc.) are not repaired. See module comment.
    // Python does html.unescape twice — handles cases where the source
    // text was double-escaped (e.g. `&amp;amp;` -> `&amp;` -> `&`).
    let first = html_escape::decode_html_entities(text).into_owned();
    let second = html_escape::decode_html_entities(&first).into_owned();
    second.trim().to_string()
}

/// `prompt_clean(text)` — basic_clean + whitespace_clean.
pub fn prompt_clean(text: &str) -> String {
    whitespace_clean(&basic_clean(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_internal_whitespace() {
        assert_eq!(prompt_clean("a   b\t\tc\n\nd"), "a b c d");
    }

    #[test]
    fn trims_outer_whitespace() {
        assert_eq!(prompt_clean("  hello   world  "), "hello world");
    }

    #[test]
    fn unescapes_html_entities() {
        // Single layer.
        assert_eq!(prompt_clean("Tom &amp; Jerry"), "Tom & Jerry");
        // Numeric entity for `'`.
        assert_eq!(prompt_clean("it&#39;s"), "it's");
    }

    #[test]
    fn unescapes_double_encoded_html() {
        // `&amp;amp;` -> `&amp;` -> `&`. Python's double unescape covers this.
        assert_eq!(prompt_clean("A &amp;amp; B"), "A & B");
    }

    #[test]
    fn handles_unicode_whitespace() {
        // U+00A0 NBSP and U+3000 ideographic space both collapse.
        assert_eq!(prompt_clean("a\u{00A0}b\u{3000}c"), "a b c");
    }

    #[test]
    fn empty_input() {
        assert_eq!(prompt_clean(""), "");
        assert_eq!(prompt_clean("   "), "");
    }

    #[test]
    fn no_change_for_clean_input() {
        assert_eq!(prompt_clean("a cat on a mat"), "a cat on a mat");
    }
}
