//! Contacts tool — CardDAV name→email/phone lookup + add over SOGo.
//!
//! Resolves "email César" / "what's María's number?" to an address from the
//! shared SOGo Personal Address Book so you don't type addresses. Raw CardDAV
//! over `reqwest`: one `addressbook-query` REPORT pulls every card's vCard
//! inline, then a tiny hand-rolled vCard parser reads FN/EMAIL/TEL/ORG (no
//! CardDAV/vCard crate — same hand-built approach as the calendar tool's
//! CalDAV). `add` PUTs a vCard 3.0.
//!
//! The CardDAV host comes from trusted config (not the LLM), so there's no SSRF
//! surface here. Admin-only at `tools::agent::role_allows` (could open to adult
//! later). For a LAN CardDAV server, heed the private-IP SSRF gate
//! (`reference_caldav_ssrf_private_ip_gate`).

use std::time::Duration as StdDuration;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::config::ContactsConfig;

/// CardDAV REPORT body: every card's vCard inline (we filter/parse client-side —
/// a personal addressbook is small, so one round-trip beats server-side filters).
const ADDRESSBOOK_QUERY: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<C:addressbook-query xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:carddav">
  <D:prop><D:getetag/><C:address-data/></D:prop>
</C:addressbook-query>"#;

/// A contact reduced to the fields worth resolving.
#[derive(Debug, Clone, Default)]
struct Contact {
    name: String,
    emails: Vec<String>,
    phones: Vec<String>,
    org: Option<String>,
}

#[derive(Deserialize)]
struct ContactArgs {
    action: String,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    email: Option<String>,
    #[serde(default)]
    phone: Option<String>,
}

pub struct ContactsTool {
    http: reqwest::Client,
    carddav_url: String,
    user: String,
    password: String,
}

impl ContactsTool {
    /// Build from `[tools.contacts]`. Returns None (skipping registration) when
    /// disabled or missing the CardDAV url / credentials.
    pub fn new(cfg: &ContactsConfig) -> Option<Self> {
        if !cfg.enabled.unwrap_or(false) {
            return None;
        }
        let url = match cfg.carddav_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => {
                warn!("[tools.contacts] enabled but carddav_url missing — contacts tool not registered");
                return None;
            }
        };
        let user = cfg.user.clone().unwrap_or_default();
        let password = cfg.password.clone().unwrap_or_default();
        if user.is_empty() || password.is_empty() {
            warn!("[tools.contacts] enabled but user/password missing — contacts tool not registered");
            return None;
        }
        Some(Self {
            http: reqwest::Client::builder()
                .timeout(StdDuration::from_secs(20))
                .build()
                .expect("Failed to build contacts HTTP client"),
            carddav_url: url,
            user,
            password,
        })
    }

    /// Pull every card from the addressbook (one REPORT) and parse the vCards.
    async fn fetch_all(&self) -> Result<Vec<Contact>> {
        let method = reqwest::Method::from_bytes(b"REPORT").expect("REPORT is a valid method");
        let resp = self
            .http
            .request(method, &self.carddav_url)
            .basic_auth(&self.user, Some(&self.password))
            .header("Depth", "1")
            .header("Content-Type", "application/xml; charset=utf-8")
            .body(ADDRESSBOOK_QUERY)
            .send()
            .await
            .context("CardDAV REPORT request failed")?;
        if !resp.status().is_success() {
            return Err(anyhow!("CardDAV REPORT returned HTTP {}", resp.status()));
        }
        let xml = resp.text().await.context("read CardDAV response body")?;
        Ok(parse_addressbook(&xml))
    }

    /// PUT a vCard to `{collection}/{uid}.vcf`.
    async fn carddav_put(&self, uid: &str, vcard: &str) -> Result<()> {
        let url = format!("{}/{}.vcf", self.carddav_url, uid);
        let resp = self
            .http
            .put(&url)
            .basic_auth(&self.user, Some(&self.password))
            .header("Content-Type", "text/vcard; charset=utf-8")
            .body(vcard.to_string())
            .send()
            .await
            .context("CardDAV PUT request failed")?;
        if !resp.status().is_success() {
            return Err(anyhow!("CardDAV PUT returned HTTP {}", resp.status()));
        }
        Ok(())
    }

    async fn do_search(&self, query: Option<&str>) -> Result<String> {
        let all = self.fetch_all().await?;
        let q = query.map(str::trim).filter(|s| !s.is_empty());
        let filtered: Vec<&Contact> = match q {
            Some(q) => {
                let ql = q.to_lowercase();
                all.iter()
                    .filter(|c| {
                        c.name.to_lowercase().contains(&ql)
                            || c.org.as_deref().unwrap_or("").to_lowercase().contains(&ql)
                            || c.emails.iter().any(|e| e.to_lowercase().contains(&ql))
                    })
                    .collect()
            }
            None => all.iter().collect(),
        };
        Ok(render_contacts(&filtered, q))
    }

    async fn do_add(&self, args: &ContactArgs) -> Result<String> {
        let name = args
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("`name` is required to add a contact"))?;
        let email = args.email.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let phone = args.phone.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if email.is_none() && phone.is_none() {
            return Err(anyhow!("add a contact with at least an `email` or a `phone`"));
        }
        let uid = format!("muninn-{:032x}", rand::random::<u128>());
        let vcard = build_vcard(&uid, name, email, phone);
        self.carddav_put(&uid, &vcard).await?;
        Ok(format!(
            "Added contact {name}{}{}.",
            email.map(|e| format!(" <{e}>")).unwrap_or_default(),
            phone.map(|p| format!(" tel {p}")).unwrap_or_default(),
        ))
    }
}

// ── vCard build + parse (hand-rolled — no vcard crate) ──

fn build_vcard(uid: &str, name: &str, email: Option<&str>, phone: Option<&str>) -> String {
    let mut v = format!("BEGIN:VCARD\r\nVERSION:3.0\r\nUID:{uid}\r\nFN:{name}\r\nN:{name};;;;\r\n");
    if let Some(e) = email {
        v.push_str(&format!("EMAIL;TYPE=INTERNET:{e}\r\n"));
    }
    if let Some(p) = phone {
        v.push_str(&format!("TEL;TYPE=CELL:{p}\r\n"));
    }
    v.push_str("END:VCARD\r\n");
    v
}

/// Pull every `BEGIN:VCARD … END:VCARD` block out of a CardDAV multistatus and
/// parse each. We unescape XML entities first and key off the vCard delimiters
/// rather than walking the DAV XML — the vCard markers never appear in the
/// envelope, so this is both simpler and robust to namespace-prefix variation.
fn parse_addressbook(xml: &str) -> Vec<Contact> {
    let text = xml_unescape(xml);
    let mut out = Vec::new();
    let mut rest = text.as_str();
    const END: &str = "END:VCARD";
    while let Some(b) = rest.find("BEGIN:VCARD") {
        let tail = &rest[b..];
        let Some(e) = tail.find(END) else { break };
        let card = &tail[..e + END.len()];
        if let Some(c) = parse_vcard(card) {
            out.push(c);
        }
        rest = &tail[e + END.len()..];
    }
    out
}

/// Decode XML entities — named (`&lt;` etc.) AND numeric character references
/// (`&#233;` → é, `&#xE9;` → é), which SOGo uses heavily for accented names. An
/// unrecognized/over-long `&…` is left literal so stray ampersands survive.
fn xml_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..]; // starts at '&'
        // Look for a ';' within a sane window; a distant one means it isn't an entity.
        let decoded = after[1..]
            .find(';')
            .filter(|&semi| semi > 0 && semi <= 12)
            .and_then(|semi| {
                let body = &after[1..1 + semi];
                let ch = match body {
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ if body.starts_with("#x") || body.starts_with("#X") => {
                        u32::from_str_radix(&body[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if body.starts_with('#') => {
                        body[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                ch.map(|c| (c, semi))
            });
        match decoded {
            Some((c, semi)) => {
                out.push(c);
                rest = &after[1 + semi + 1..]; // past the ';'
            }
            None => {
                out.push('&');
                rest = &after[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_vcard(card: &str) -> Option<Contact> {
    // Unfold folded lines (a line starting with space/tab continues the prior).
    let mut logical: Vec<String> = Vec::new();
    for raw in card.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if (line.starts_with(' ') || line.starts_with('\t')) && !logical.is_empty() {
            logical.last_mut().unwrap().push_str(&line[1..]);
        } else {
            logical.push(line.to_string());
        }
    }

    let mut c = Contact::default();
    let mut n_fallback: Option<String> = None;
    for line in &logical {
        let Some((head, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        // Property name is the token before any ;params.
        let prop = head.split(';').next().unwrap_or(head).to_ascii_uppercase();
        match prop.as_str() {
            "FN" => c.name = value.to_string(),
            "EMAIL" => {
                let e = value.strip_prefix("mailto:").unwrap_or(value).to_string();
                if !c.emails.iter().any(|x| x.eq_ignore_ascii_case(&e)) {
                    c.emails.push(e);
                }
            }
            "TEL" => {
                let p = value.strip_prefix("tel:").unwrap_or(value).to_string();
                if !c.phones.contains(&p) {
                    c.phones.push(p);
                }
            }
            "ORG" => c.org = Some(value.replace(';', " ").split_whitespace().collect::<Vec<_>>().join(" ")),
            "N" => {
                if n_fallback.is_none() {
                    // Structured N: Family;Given;Additional;Prefix;Suffix → "Given Family".
                    let parts: Vec<&str> = value.split(';').collect();
                    let given = parts.get(1).copied().unwrap_or("").trim();
                    let family = parts.first().copied().unwrap_or("").trim();
                    let nm = format!("{given} {family}").trim().to_string();
                    if !nm.is_empty() {
                        n_fallback = Some(nm);
                    }
                }
            }
            _ => {}
        }
    }
    if c.name.is_empty() {
        if let Some(n) = n_fallback {
            c.name = n;
        }
    }
    if c.name.is_empty() && c.emails.is_empty() && c.phones.is_empty() {
        return None;
    }
    Some(c)
}

fn render_contacts(contacts: &[&Contact], query: Option<&str>) -> String {
    if contacts.is_empty() {
        return match query {
            Some(q) => format!("No contacts matching \"{q}\"."),
            None => "No contacts in the address book yet.".to_string(),
        };
    }
    let header = match query {
        Some(q) => format!("{} contact(s) matching \"{q}\":\n", contacts.len()),
        None => format!("{} contact(s):\n", contacts.len()),
    };
    let mut out = header;
    for c in contacts {
        let mut line = format!("- {}", if c.name.is_empty() { "(no name)" } else { &c.name });
        if !c.emails.is_empty() {
            line.push_str(&format!(" — {}", c.emails.join(", ")));
        }
        if !c.phones.is_empty() {
            line.push_str(&format!(" · tel {}", c.phones.join(", ")));
        }
        if let Some(org) = &c.org {
            if !org.is_empty() {
                line.push_str(&format!(" · {org}"));
            }
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[async_trait]
impl Tool for ContactsTool {
    fn name(&self) -> &str {
        "contacts"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "contacts".to_string(),
                description: "Look up and store contacts (CardDAV address book). actions: \
'search' (find people by name, email, or org with `query` — use this to resolve a name like \"César\" to an email address before sending mail), \
'list' (all contacts, no args), \
'add' (`name` required + at least one of `email`/`phone`). \
Returns name — email · phone · org. To 'email <person>', search here first, then call the `email` tool's send with the resolved address."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["search","list","add"], "description": "What to do." },
                        "query": { "type": "string", "description": "For search: a name, partial name, email, or org to match." },
                        "name": { "type": "string", "description": "For add: the person's full name." },
                        "email": { "type": "string", "description": "For add: email address." },
                        "phone": { "type": "string", "description": "For add: phone number." }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: ContactArgs =
            serde_json::from_str(arguments).context("Failed to parse contacts arguments")?;
        let action = args.action.trim().to_lowercase();
        debug!("contacts action={action} query={:?}", args.query);
        match action.as_str() {
            "search" => self.do_search(args.query.as_deref()).await,
            "list" => self.do_search(None).await,
            "add" => self.do_add(&args).await,
            other => Err(anyhow!("unknown contacts action '{other}' (use search/list/add)")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version="1.0"?><D:multistatus xmlns:D="DAV:">
<D:response><D:href>/c/1.vcf</D:href><D:propstat><D:prop>
<C:address-data>BEGIN:VCARD&#13;&#10;VERSION:3.0&#13;&#10;FN:C&#233;sar L&#243;pez&#13;&#10;EMAIL;TYPE=INTERNET:cesar@example.com&#13;&#10;TEL;TYPE=CELL:+1-506-555-0101&#13;&#10;ORG:Crystaline&#13;&#10;END:VCARD</C:address-data>
</D:prop></D:propstat></D:response>
<D:response><D:href>/c/2.vcf</D:href><D:propstat><D:prop>
<C:address-data>BEGIN:VCARD
VERSION:3.0
N:Garcia;Maria;;;
EMAIL:mailto:maria@example.com
END:VCARD</C:address-data>
</D:prop></D:propstat></D:response>
</D:multistatus>"#;

    #[test]
    fn parses_multiple_cards() {
        let cs = parse_addressbook(SAMPLE);
        assert_eq!(cs.len(), 2);
        // Numeric entities (&#233; / &#243;) must decode to the real accented name.
        assert_eq!(cs[0].name, "César López");
        assert_eq!(cs[0].emails, vec!["cesar@example.com"]);
        assert_eq!(cs[0].phones, vec!["+1-506-555-0101"]);
        assert_eq!(cs[0].org.as_deref(), Some("Crystaline"));
    }

    #[test]
    fn unescape_handles_named_numeric_and_hex_and_literals() {
        assert_eq!(xml_unescape("a&lt;b&gt;c&amp;d"), "a<b>c&d");
        assert_eq!(xml_unescape("Caf&#233; &#x41;"), "Café A");
        // A bare & with no nearby ';' stays literal.
        assert_eq!(xml_unescape("Tom & Jerry"), "Tom & Jerry");
    }

    #[test]
    fn n_fallback_and_mailto_stripping() {
        let cs = parse_addressbook(SAMPLE);
        // Second card has no FN → name comes from structured N "Given Family".
        assert_eq!(cs[1].name, "Maria Garcia");
        // mailto: prefix stripped.
        assert_eq!(cs[1].emails, vec!["maria@example.com"]);
    }

    #[test]
    fn render_filters_and_resolves() {
        let cs = parse_addressbook(SAMPLE);
        let refs: Vec<&Contact> = cs.iter().collect();
        let out = render_contacts(&refs, Some("crystaline"));
        // matched by org (we filter in do_search; render just formats here)
        assert!(out.contains("cesar@example.com"));
    }

    #[test]
    fn empty_addressbook_renders_cleanly() {
        let cs = parse_addressbook("<D:multistatus xmlns:D=\"DAV:\"></D:multistatus>");
        assert!(cs.is_empty());
        assert!(render_contacts(&[], Some("x")).contains("No contacts matching"));
        assert!(render_contacts(&[], None).contains("No contacts"));
    }

    #[test]
    fn vcard_build_roundtrips_through_parser() {
        let v = build_vcard("uid1", "Bob Smith", Some("bob@x.com"), Some("555-1234"));
        let c = parse_vcard(&v).unwrap();
        assert_eq!(c.name, "Bob Smith");
        assert_eq!(c.emails, vec!["bob@x.com"]);
        assert_eq!(c.phones, vec!["555-1234"]);
    }
}
