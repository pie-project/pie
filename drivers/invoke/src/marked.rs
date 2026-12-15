//! A forced call whose tags are special tokens (MiniCPM5's `<function`,
//! `<param`, `</param>`, `</function>`): no grammar's mask allows a special
//! token, so each tag is held by its id and a grammar holds only what stands
//! between two. Plain state: the driver masks by what [`Marked::need`] says
//! and tells it the tokens that end a text.

/// The tags' tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tags {
    pub function: u32,
    pub function_end: u32,
    pub param: u32,
    pub param_end: u32,
}

/// Text between two tags, each a grammar's ([`grammars`], by this order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// The lines between the reasoning and a call, or two calls.
    Lead,
    /// ` name="f">`, of a tool.
    Name,
    /// ` name="k">` and the value.
    Param,
}

/// What may come next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Need {
    /// One of these tokens.
    Tokens(Vec<u32>),
    /// Text, and then one of the tokens that end it.
    Text { what: Held, until: Vec<u32> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// Ahead of the first call.
    Start,
    Text(Held),
    /// Past an argument.
    Argument,
    /// Past a call: the turn's end, or another.
    Call,
}

#[derive(Clone, Debug)]
pub struct Marked {
    tags: Tags,
    stops: Vec<u32>,
    /// One call, or at least one.
    one: bool,
    at: At,
}

impl Marked {
    pub fn new(tags: Tags, stops: Vec<u32>, one: bool) -> Self {
        Self {
            tags,
            stops,
            one,
            at: At::Start,
        }
    }

    pub fn need(&self) -> Need {
        let t = self.tags;
        let text = |what, until| Need::Text { what, until };
        match self.at {
            At::Start => text(Held::Lead, vec![t.function]),
            At::Text(Held::Param) => text(Held::Param, vec![t.param_end]),
            At::Text(what) => text(what, vec![t.param, t.function_end]),
            At::Argument => Need::Tokens(vec![t.param, t.function_end]),
            At::Call if self.one => Need::Tokens(self.stops.clone()),
            At::Call => {
                let mut until = self.stops.clone();
                until.push(t.function);
                text(Held::Lead, until)
            }
        }
    }

    /// Past one of the tokens [`Marked::need`] named.
    pub fn take(&mut self, token: u32) -> Result<(), String> {
        let (Need::Tokens(allowed) | Need::Text { until: allowed, .. }) = self.need();
        if !allowed.contains(&token) {
            return Err(format!("token {token} is none of {allowed:?}"));
        }
        let t = self.tags;
        self.at = match token {
            _ if token == t.function => At::Text(Held::Name),
            _ if token == t.param => At::Text(Held::Param),
            _ if token == t.param_end => At::Argument,
            _ => At::Call,
        };
        Ok(())
    }
}

/// The grammars of what stands between the tags, by [`Held`], for calls to
/// the tools of `names`.
pub fn grammars(names: &str) -> [String; 3] {
    [
        r#"root ::= "\n"? "\n"?"#.to_string(),
        format!("root ::= \" name=\\\"\" tool \"\\\">\"\ntool ::= {names}"),
        r#"root ::= " name=\"" key "\">" (plain | "<![CDATA[" data "]]" "]"* ">")
key ::= [A-Za-z0-9_.-]+
plain ::= ([^<&\n] [^<&\n]*)?
data ::= ([^\]] | "]" [^\]] | "]" "]"+ [^>\]])*"#
            .to_string(),
    ]
}

#[cfg(test)]
mod tests {
    use inferlet::guide::{Guide, Hold, check_cuts};

    use super::*;

    const T: Tags = Tags {
        function: 1,
        function_end: 2,
        param: 3,
        param_end: 4,
    };

    #[test]
    fn a_call_is_held_tag_by_tag() {
        for one in [true, false] {
            let mut m = Marked::new(T, vec![9], one);
            assert!(m.clone().take(9).is_err());
            for _ in 0..2 {
                m.take(1).unwrap();
                assert!(m.clone().take(9).is_err());
                m.take(3).unwrap();
                assert!(m.clone().take(2).is_err());
                m.take(4).unwrap();
                m.take(2).unwrap();
                if one {
                    assert_eq!(m.need(), Need::Tokens(vec![9]));
                    break;
                }
                let until = vec![9, 1];
                let what = Held::Lead;
                assert_eq!(m.need(), Need::Text { what, until });
            }
            m.take(9).unwrap();
        }
    }

    /// The calls' frame by itself, what it needs its mask.
    struct Frame(Marked, bool);

    impl Hold for Frame {
        fn mask(&self) -> Vec<u32> {
            match self.0.need() {
                Need::Tokens(allowed) => allowed,
                Need::Text { what, until } => [&[100 + what as u32], &until[..]].concat(),
            }
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            if matches!(self.0.need(), Need::Text { until, .. } if !until.contains(&token)) {
                return Ok(());
            }
            self.1 = token == 9;
            self.0.take(token)
        }

        fn ended(&self) -> bool {
            self.1
        }
    }

    #[test]
    fn a_turn_cut_at_a_tag_or_between_two_goes_on_where_it_stood() {
        const CLOSE: u32 = 5;
        // A name, two arguments, and the call's end.
        let call = [1, 20, 3, 21, 22, 4, 3, 23, 4, 2];
        for (one, turn) in [
            (true, [&[20, 1, CLOSE][..], &call, &[9]].concat()),
            (false, [&[CLOSE][..], &call, &[24], &call, &[9]].concat()),
        ] {
            let frame = || Frame(Marked::new(T, vec![9], one), false);
            check_cuts(|| Guide::by(frame()).past(CLOSE), &turn);
        }
    }
}
