//! The seq2seq driver: a text encoder-decoder over the OpenAI chat and
//! completions APIs.
//!
//! A request's text (a completion's prompt, or its last user message) is
//! encoded once by the `encode` reading, between the tokens the model gives
//! the roles `bos` and `eos`, each only where it states one. The encoder's
//! `hidden` rows are then the memory every `decode` fire reads
//! ([`compat::seq2seq`]). The decoder opens on the tokens the model's meta
//! states as `decoder_start` (the release's `decoder_start_token_id`, and its
//! `forced_bos_token_id` where it has one) and writes until `eos` or the
//! request's `max_tokens`: greedily at temperature 0, else drawn at it. A
//! stream is answered whole.

use compat::seq2seq::{self, Attending, Pick};
use compat::{Finish, Finished, Host, Role, emit_json, reply};
use inferlet::eta::prelude::*;
use inferlet::model;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let (mut call, model) = compat::turn::open(&req, &args, false, Seq2seq::load).await?;
    let text = match (&call.req.raw_prompt, &call.req.prompt_tokens) {
        (Some(raw), _) => raw.clone(),
        (None, Some(_)) => {
            return Err(call
                .protocol
                .invalid("this driver encodes text: send the prompt as text".to_string())
                .into());
        }
        (None, None) => match call
            .req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
        {
            Some(m) => m.content.clone(),
            None => {
                return Err(call
                    .protocol
                    .invalid(
                        "an encoder-decoder answers a user message: this request has none"
                            .to_string(),
                    )
                    .into());
            }
        },
    };
    let sampling = &call.req.sampling;
    let temperature = sampling.temperature.unwrap_or(1.0);
    let pick = if temperature > 0.0 {
        Pick::Draw {
            temperature,
            seed: sampling.seed.unwrap_or(0),
        }
    } else {
        Pick::Greedy
    };
    let said = model
        .answer(&text, call.req.max_tokens, pick)
        .await
        .map_err(|why| -> inferlet::Response { call.protocol.server(why).into() })?;
    let mut done = Finished::new(said.finish, said.content);
    done.prompt_tokens = said.prompt_tokens;
    done.completion_tokens = said.tokens.len();
    done.token_ids = said.tokens;
    let host = Host {
        short_id: call.short_id.clone(),
        created: call.incoming.time,
        model: model::name(),
        prefix_tokens: 0,
    };
    call.req.stream = false;
    Ok(reply(&emit_json(&call.protocol, &call.req, &host, &[done])))
}

/// What the model wrote: its text, its tokens and why it stopped.
struct Said {
    content: String,
    tokens: Vec<u32>,
    prompt_tokens: usize,
    finish: Finish,
}

/// The bound model's two readings, and the tokens it frames them with.
struct Seq2seq {
    attending: Attending,
    bos: Option<u32>,
    eos: u32,
    start: Vec<u32>,
}

impl Seq2seq {
    fn load(_args: &serde_json::Value, _time: u64) -> std::result::Result<Seq2seq, String> {
        let encode = model::lane_of(&[("reading", "encode")])
            .map_err(|why| format!("this model has no `encode` reading: {why}"))?;
        let hidden = encode
            .outputs
            .iter()
            .find(|o| o.name == "hidden")
            .ok_or("the `encode` reading writes no `hidden`")?
            .width;
        let attending = Attending::of_decode()?;
        if attending.width() != hidden {
            return Err(format!(
                "the encoder writes {hidden} wide and the decoder reads {} wide",
                attending.width()
            ));
        }
        let start = inferlet::meta::meta_value()?
            .get("decoder_start")
            .and_then(serde_json::Value::as_array)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
                    .collect::<Vec<u32>>()
            })
            .filter(|ids| !ids.is_empty())
            .ok_or(
                "this model's meta states no `decoder_start`, the tokens its decoder opens on",
            )?;
        Ok(Seq2seq {
            attending,
            bos: inferlet::tokenizer::role("bos").ok(),
            eos: inferlet::tokenizer::role("eos")?,
            start,
        })
    }

    async fn answer(
        &self,
        text: &str,
        max_tokens: usize,
        pick: Pick<'_>,
    ) -> std::result::Result<Said, String> {
        let mut ids: Vec<u32> = self.bos.into_iter().collect();
        ids.extend(model::encode(text));
        ids.push(self.eos);
        // A lane holds the encoder's rows, then the decoder's tokens: a text
        // past the table it is read by is refused, an answer stops where the
        // context or the table does.
        let max_tokens = max_tokens
            .min(self.attending.answer_room(ids.len(), self.start.len())?)
            .min(self.attending.room(ids.len(), self.start.len())?);
        let n = ids.len() as u32;
        let pipe = Pipeline::new();
        let pass = ForwardPass::new();
        pass.release_on_drop();
        pass.switch(0, "reading", "encode")?;
        let tokens: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        pass.embed(&Channel::from(tokens), &Channel::from([0u32, n]))?;
        // The encoder attends its lane's rows as one group.
        pass.group(0, 0)?;
        let memory = seq2seq::encode(pass, "hidden", n, self.attending.width(), &pipe).await?;
        let seated =
            self.attending
                .seat(&memory, (self.start.len() + max_tokens) as u32, self.eos)?;
        let written = seated
            .decode(
                &self.start,
                &[self.eos],
                max_tokens,
                pick,
                &pipe,
                &mut |_| {},
            )
            .await?;
        pipe.close();
        // `decode` writes no stop token, ending on one drawn or at
        // `max_tokens` written: fewer than that is eos drawn.
        let finish = if written.len() < max_tokens {
            Finish::Stop
        } else {
            Finish::Length
        };
        Ok(Said {
            content: model::decode(&written).unwrap_or_default(),
            tokens: written,
            prompt_tokens: ids.len(),
            finish,
        })
    }
}
