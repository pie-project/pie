//! The ids a conversation's calls are written with. Mistral's templates
//! take nine letters or digits and nothing else, and an API's ids are
//! longer: each is given one here, for the prompt alone. An id always gets
//! the same one, so a conversation that grows keeps its prefix.

use inferlet_wire::Message;

const LENGTH: usize = 9;
const DIGITS: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The calls written so far. Plain state.
#[derive(Debug, Default)]
pub struct Ids {
    calls: Vec<Call>,
}

#[derive(Debug)]
struct Call {
    /// The API's id, or the call's place where the API gave none (Gemini).
    given: String,
    name: String,
    written: String,
    answered: bool,
}

impl Ids {
    /// The id to write a call with: its own where that is nine letters or
    /// digits, else one made from it.
    pub fn call(&mut self, id: &str, name: &str) -> String {
        let given = if id.is_empty() {
            format!("#{}", self.calls.len())
        } else {
            id.to_string()
        };
        // The same id again is the same call's.
        let written = match self.calls.iter().find(|c| c.given == given) {
            Some(call) => call.written.clone(),
            None => {
                let fits =
                    given.len() == LENGTH && given.bytes().all(|b| b.is_ascii_alphanumeric());
                let mut written = if fits { given.clone() } else { made(&given, 0) };
                let mut turn = 1;
                while self.calls.iter().any(|c| c.written == written) {
                    written = made(&given, turn);
                    turn += 1;
                }
                written
            }
        };
        self.calls.push(Call {
            given,
            name: name.into(),
            written: written.clone(),
            answered: false,
        });
        written
    }

    /// The id of the call `m`, a tool's result, answers: the one it names,
    /// or, where it names none, the first call not yet answered, its own
    /// tool's if there is one.
    pub fn answer(&mut self, m: &Message) -> Result<String, String> {
        let named = m.tool_call_id.as_deref().filter(|id| !id.is_empty());
        let at = match named {
            Some(id) => self.calls.iter().rposition(|c| c.given == id),
            None => {
                let open = |c: &Call| !c.answered;
                self.calls
                    .iter()
                    .position(|c| open(c) && m.tool_name.as_ref() == Some(&c.name))
                    .or_else(|| self.calls.iter().position(open))
            }
        };
        let Some(at) = at else {
            return Err(match named {
                Some(id) => format!("a tool's result answers the call `{id}`, which no turn makes"),
                None => "a tool's result answers no call".into(),
            });
        };
        self.calls[at].answered = true;
        Ok(self.calls[at].written.clone())
    }
}

/// Nine digits of `id`'s FNV-1a hash, `turn` mixed in.
fn made(id: &str, turn: u8) -> String {
    let mut hash = id
        .bytes()
        .chain([turn])
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    (0..LENGTH)
        .map(|_| {
            let digit = DIGITS[(hash % 62) as usize];
            hash /= 62;
            char::from(digit)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferlet_wire::{Role, call_id};

    fn result(id: Option<&str>, name: Option<&str>) -> Message {
        let mut m = Message::text(Role::Tool, "ok");
        m.tool_call_id = id.map(str::to_string);
        m.tool_name = name.map(str::to_string);
        m
    }

    #[test]
    fn ids_of_one_conversation_do_not_collide() {
        let mut ids = Ids::default();
        let mut written = std::collections::HashSet::new();
        // As this server names them, across responses, choices and calls.
        for response in 0..200 {
            for choice in 0..2 {
                for call in 0..5 {
                    let given = call_id(&format!("{response:012}"), choice, call);
                    let id = ids.call(&given, "f");
                    assert_eq!(id.len(), 9);
                    assert!(id.bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
                    assert!(written.insert(id), "{given}");
                }
            }
        }
        // One already taken is not written twice, even where it would fit.
        let mut ids = Ids::default();
        let taken = ids.call("call_abc_0", "f");
        let other = ids.call(&taken, "f");
        assert_ne!(other, taken);
        assert_eq!(
            ids.answer(&result(Some("call_abc_0"), None)),
            Ok(taken.clone())
        );
        assert_eq!(ids.answer(&result(Some(&taken), None)), Ok(other));
    }

    #[test]
    fn an_id_is_written_the_same_however_the_conversation_grows() {
        let (mut short, mut long) = (Ids::default(), Ids::default());
        let first = short.call("call_abc_0", "f");
        assert_eq!(long.call("call_abc_0", "f"), first);
        long.call("call_abc_1", "g");
        assert_eq!(long.answer(&result(Some("call_abc_0"), None)), Ok(first));
        assert_eq!(long.call("abcdefghi", "f"), "abcdefghi");
        assert_eq!(made("call_abc_0", 0), "3IlVwHzOL");
    }

    #[test]
    fn a_result_with_no_id_answers_the_first_open_call() {
        let mut ids = Ids::default();
        let (f, g, h) = (ids.call("", "f"), ids.call("", "g"), ids.call("", "g"));
        assert_ne!(g, h);
        assert_eq!(ids.answer(&result(None, Some("g"))), Ok(g));
        assert_eq!(ids.answer(&result(None, Some("g"))), Ok(h));
        assert_eq!(ids.answer(&result(None, None)), Ok(f));
        assert!(ids.answer(&result(None, None)).is_err());
        assert!(
            ids.answer(&result(Some("x"), None))
                .unwrap_err()
                .contains("`x`")
        );
    }
}
