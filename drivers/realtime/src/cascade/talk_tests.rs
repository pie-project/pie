//! Whole conversations against scripted models: the turns come at stated
//! chunks, the chat model answers and the voice speaks 50 ms a character as
//! soon as they are asked.

use super::*;
use std::collections::BTreeMap;

const CHUNK: f64 = 0.32;
const RATE: u32 = 8000;

enum Answer {
    Says(&'static str, &'static [&'static str]),
    Fails,
}
use Answer::{Fails, Says};

struct Run {
    talk: Talk,
    answers: VecDeque<Answer>,
    /// The chat model's requests.
    asked: Vec<Vec<Rc<Value>>>,
    voiced: Vec<String>,
    dropped: Vec<u64>,
    /// What the client was told, and at which chunk.
    told: Vec<(u64, String, Value)>,
    /// The tokens the chat model takes: 13 a second of audio, one a word.
    takes: usize,
    forgot: Vec<usize>,
    /// The results a tool gives at once.
    tool: Option<&'static str>,
    k: u64,
}

impl Run {
    fn new(answers: impl IntoIterator<Item = Answer>) -> Run {
        Run {
            talk: Talk::new("t".into(), Format::Pcm(RATE), Format::Pcm(RATE), CHUNK),
            answers: answers.into_iter().collect(),
            asked: Vec::new(),
            voiced: Vec::new(),
            dropped: Vec::new(),
            told: Vec::new(),
            takes: usize::MAX,
            forgot: Vec::new(),
            tool: None,
            k: 0,
        }
    }

    /// Does what the conversation asks, until it asks nothing.
    fn settle(&mut self) {
        loop {
            let does = self.talk.take();
            if does.is_empty() {
                return;
            }
            for what in does {
                match what {
                    Do::Tell(kind, event) => {
                        let call = event["call_id"].as_str().map(str::to_string);
                        if let (true, Some(output), Some(call)) =
                            (kind.ends_with("arguments.done"), self.tool, call)
                        {
                            let item = json!({"type": "function_call_output", "call_id": call,
                                "output": output});
                            self.talk.item_created(item).unwrap();
                            self.talk.respond().unwrap();
                        }
                        self.told.push((self.k, kind, event));
                    }
                    Do::Forgot(turns) => self.forgot.push(turns),
                    Do::Think { step, messages }
                        if messages.iter().map(tokens).sum::<usize>() > self.takes =>
                    {
                        self.talk.thought(step, Thought::TooLong("full".into()));
                    }
                    Do::Think { step, messages } => {
                        self.asked.push(messages);
                        match self.answers.pop_front().unwrap_or(Says("Okay then.", &[])) {
                            Fails => self.talk.thought(step, Thought::Failed("out".into())),
                            Says(text, calls) => {
                                self.talk.thought(step, Thought::Working);
                                for word in text.split_inclusive(' ') {
                                    self.talk.thought(step, Thought::Text(word.into()));
                                }
                                let call = |id: &&str| Call {
                                    id: (*id).into(),
                                    name: "look".into(),
                                    arguments: "{}".into(),
                                };
                                let calls = calls.iter().map(call).collect();
                                self.talk.thought(step, Thought::Done(calls));
                            }
                        }
                    }
                    Do::Speak { clip, text } => {
                        let samples = text.chars().count() * RATE as usize / 20;
                        self.voiced.push(text);
                        self.talk.voiced(clip, Voiced::Audio(vec![0.1; samples]));
                        self.talk.voiced(clip, Voiced::Done);
                    }
                    Do::Drop(ids) => self.dropped.extend(ids),
                }
            }
        }
    }

    /// `chunks` more of the user's audio, its `turns` at the chunks stated.
    fn hear(&mut self, chunks: u64, turns: &[(u64, Turn)]) {
        for _ in 0..chunks {
            self.talk.hear(&[0.0; (CHUNK * RATE as f64) as usize]);
            let now: Vec<Turn> = (turns.iter().filter(|(k, _)| *k == self.k))
                .map(|(_, turn)| *turn)
                .collect();
            self.talk.turns(self.k, &now, 0);
            self.settle();
            self.k += 1;
        }
    }

    fn at(&self, kind: &str) -> Vec<u64> {
        let of = self.told.iter().filter(|(_, k, _)| k == kind);
        of.map(|(k, ..)| *k).collect()
    }

    /// The status and transcript of each response, its events checked: one
    /// after another, each ended once and nothing told of it after.
    fn responses(&self) -> Vec<(String, String)> {
        let (mut on, mut out) = (None, Vec::new());
        let mut items: BTreeMap<String, usize> = BTreeMap::new();
        for (_, kind, event) in &self.told {
            let id = |v: &Value| v.as_str().map(str::to_string);
            match kind.as_str() {
                "response.created" => {
                    assert_eq!(on, None, "one at a time");
                    on = id(&event["response"]["id"]);
                }
                "response.done" => {
                    assert_eq!(on.take(), id(&event["response"]["id"]));
                    let output = event["response"]["output"].as_array().unwrap();
                    let said =
                        |o: &Value| Some(o["content"][0]["transcript"].as_str()?.to_string());
                    let said = output.iter().find_map(said).unwrap_or_default();
                    out.push((id(&event["response"]["status"]).unwrap(), said));
                }
                _ if event["response_id"].is_string() => {
                    assert_eq!(on, id(&event["response_id"]), "{kind}");
                    match kind.as_str() {
                        "response.output_item.added" => {
                            *items.entry(id(&event["item"]["id"]).unwrap()).or_default() += 1;
                        }
                        "response.output_item.done" => {
                            *items
                                .get_mut(event["item"]["id"].as_str().unwrap())
                                .unwrap() -= 1;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        assert!(on.is_some() || items.values().all(|open| *open == 0));
        out
    }

    /// The history the chat model was last asked with, a role and its text.
    fn history(&self) -> Vec<(String, String)> {
        let text = |m: &Rc<Value>| match &m["content"] {
            Value::String(text) => text.clone(),
            _ => "(audio)".into(),
        };
        let last = self.asked.last().unwrap();
        last.iter()
            .map(|m| (m["role"].as_str().unwrap().into(), text(m)))
            .collect()
    }
}

/// The tokens a message is.
fn tokens(message: &Rc<Value>) -> usize {
    match &message["content"] {
        Value::String(text) => text.split_whitespace().count(),
        parts => {
            let audio = parts[0]["input_audio"]["data"].as_str().unwrap();
            audio.len() * 3 / 4 / (2 * RATE as usize / 13)
        }
    }
}

const START: Turn = Turn::Start { from: 1 };

fn pairs(of: &[(&str, &str)]) -> Vec<(String, String)> {
    of.iter().map(|(a, b)| ((*a).into(), (*b).into())).collect()
}

/// Drafted while the user seems to be done, a reply is asked once and heard
/// from the turn's end on, in real time; one drafted before they went on is
/// never heard and leaves nothing in the history.
#[test]
fn a_draft_is_played_at_the_turns_end_and_dropped_where_the_user_goes_on() {
    let mut run = Run::new([Says("Hello there, how can I help?", &[])]);
    run.hear(22, &[(1, START), (5, Turn::Eager), (8, Turn::End)]);
    assert_eq!(run.asked.len(), 1);
    assert_eq!(run.at("response.created"), [8]);
    let audio = run.at("response.output_audio.delta");
    assert!(audio[0] == 8 && *audio.last().unwrap() >= 11, "{audio:?}");
    let said = "Hello there, how can I help?";
    assert_eq!(run.responses(), pairs(&[("completed", said)]));

    let mut run = Run::new([Says("Never heard.", &[]), Says("The real answer.", &[])]);
    let turns = [
        (1, START),
        (4, Turn::Eager),
        (5, Turn::Resumed),
        (9, Turn::End),
    ];
    run.hear(22, &turns);
    assert_eq!(run.responses(), pairs(&[("completed", "The real answer.")]));
    assert_eq!(run.history(), pairs(&[("user", "(audio)")]));
    assert!(!run.dropped.is_empty());
}

/// A user who cuts in is heard at once: the history keeps the words they had
/// heard, by the clock, or by what the client says it had played.
#[test]
fn one_who_cuts_in_leaves_what_was_heard() {
    let text = "This is a long answer that goes on and on and will be cut in the middle.";
    let turns = [
        (1, START),
        (5, Turn::End),
        (11, Turn::Start { from: 11 }),
        (14, Turn::End),
    ];
    for played in [None, Some(500)] {
        let mut run = Run::new([Says(text, &[]), Says("Sure.", &[])]);
        run.hear(12, &turns);
        assert_eq!(run.responses(), pairs(&[("cancelled", text)]));
        assert_eq!(
            run.at("response.done"),
            run.at("input_audio_buffer.speech_started")[1..]
        );
        if let Some(ms) = played {
            let item = (run.told.iter()).find(|(_, k, _)| k == "response.output_audio.delta");
            let item = item.unwrap().2["item_id"].as_str().unwrap().to_string();
            run.talk.truncate(&item, ms).unwrap();
            assert!(run.talk.truncate("item_t0", 1).is_err());
        }
        run.hear(8, &turns);
        let kept = &run.history()[1];
        let words = kept.1.split(' ').count();
        assert!(text.starts_with(&kept.1), "{kept:?}");
        match played {
            None => assert!((6..=9).contains(&words), "{kept:?}"),
            Some(_) => assert!((1..=3).contains(&words), "{kept:?}"),
        }
        assert_eq!(run.at("input_audio_buffer.speech_started"), [1, 11]);
    }
}

/// A tool's call goes out with the words before it still playing, the turn
/// goes on once its result is in, and a client's `response.create` for it
/// asks nothing more.
#[test]
fn a_turn_goes_on_through_its_tools() {
    let look = "Let me check that order for you right now.";
    let mut run = Run::new([Says(look, &["c1"]), Says("It has shipped.", &[])]);
    run.tool = Some("shipped");
    run.hear(30, &[(1, START), (5, Turn::End)]);
    assert_eq!(run.at("response.function_call_arguments.done"), [5]);
    let said = [("completed", look), ("completed", "It has shipped.")];
    assert_eq!(run.responses(), pairs(&said));
    let history = [
        ("user", "(audio)"),
        ("assistant", look),
        ("tool", "shipped"),
    ];
    assert_eq!(run.history(), pairs(&history));
    assert_eq!(run.asked.last().unwrap()[1]["tool_calls"][0]["id"], "c1");

    // Cut in while the tool runs, its result still finds its place.
    let mut run = Run::new([Says(look, &["c1"]), Says("Fine.", &[])]);
    let turns = [
        (1, START),
        (5, Turn::End),
        (9, Turn::Start { from: 9 }),
        (12, Turn::End),
    ];
    run.hear(11, &turns);
    let item = json!({"type": "function_call_output", "call_id": "c1", "output": "late"});
    run.talk.item_created(item).unwrap();
    run.hear(9, &turns);
    let roles: Vec<String> = run.history().into_iter().map(|(role, _)| role).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "user"]);
    let of = |v: &str| json!({"type": "function_call_output", "call_id": v, "output": ""});
    assert!(run.talk.item_created(of("c9")).is_err());
}

/// A reply that fails, or stands still, is begun again once.
#[test]
fn a_reply_that_fails_is_begun_again_once() {
    let turns = [(1, START), (5, Turn::End)];
    let mut run = Run::new([Fails, Says("Here I am.", &[])]);
    run.hear(16, &turns);
    assert_eq!(run.at("error"), [5]);
    assert_eq!(run.responses(), pairs(&[("completed", "Here I am.")]));
    let mut run = Run::new([Fails, Fails, Says("Never.", &[])]);
    run.hear(16, &turns);
    assert_eq!((run.asked.len(), run.at("error").len()), (2, 2));
    assert!(run.talk.respond().is_ok(), "the conversation goes on");
}

/// A conversation that outgrows a chat request forgets its oldest turns, a
/// tool's result with its call, and goes on.
#[test]
fn a_long_conversation_forgets_its_beginning() {
    let mut run = Run::new([Says("Let me look.", &["c1"])]);
    run.tool = Some("shipped");
    // A turn of 4 chunks is 1.28 s, 27 kB of base64 at 8 kHz.
    run.talk.most = 150_000;
    let mut lengths = Vec::new();
    for turn in 0..12 {
        let from = turn * 12;
        run.hear(
            12,
            &[
                (from + 1, Turn::Start { from: from + 1 }),
                (from + 4, Turn::End),
            ],
        );
        lengths.push(run.history().len());
        assert_eq!(run.history()[0].0, "user");
        let last = if turn == 0 { "tool" } else { "user" };
        assert_eq!(run.history().last().unwrap().0, last);
    }
    assert!(lengths.iter().max() < Some(&14), "{lengths:?}");
    let drops = lengths.windows(2).filter(|w| w[1] < w[0]).count();
    assert!(
        (2..=5).contains(&drops),
        "a few turns at a time: {lengths:?}"
    );
    assert_eq!(run.at("error"), Vec::<u64>::new());
}

/// The same where it is the chat model's context that is full: it is asked
/// again with less, the instructions kept; a turn it takes at no length goes
/// unanswered, with one error, and the conversation goes on without it.
#[test]
fn a_full_context_forgets_and_a_turn_past_it_goes_unanswered() {
    let mut run = Run::new([Says("Let me look.", &["c1"])]);
    run.tool = Some("shipped");
    run.talk.instructions = "Be brief.".into();
    run.takes = 100;
    let turn = |at: u64, long: u64| {
        let start = Turn::Start { from: at + 1 };
        [(at + 1, start), (at + long, Turn::End)]
    };
    for at in 0..14 {
        run.hear(12, &turn(at * 12, 4));
        let history = run.history();
        assert_eq!(history[0], ("system".into(), "Be brief.".into()));
        assert_eq!(history[1].0, "user", "{history:?}");
    }
    assert!((2..=6).contains(&run.forgot.len()), "{:?}", run.forgot);
    let answered = run.at("response.done").len();
    assert_eq!((answered, run.at("error").len()), (15, 0));
    // Thirty chunks are 125 tokens.
    run.hear(40, &turn(168, 30));
    assert_eq!(run.at("error").len(), 1);
    assert_eq!(run.at("response.done").len(), answered);
    run.hear(12, &turn(208, 4));
    assert_eq!(run.at("response.done").len(), answered + 1);
    assert_eq!(run.at("error").len(), 1);
    assert_eq!(run.history().last().unwrap().0, "user");
}
