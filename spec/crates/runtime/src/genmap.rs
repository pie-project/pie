use spec_macros::{sketch, spec};
use std::marker::PhantomData;

#[derive(Clone, Copy)]
pub struct GenKey<M> {
    index: u32,
    generation: u32,
    marker: PhantomData<M>,
}

pub struct Store<M, T> {
    slots: Vec<(u32, Option<T>)>,
    marker: PhantomData<M>,
}

impl<M, T> Default for Store<M, T> {
    fn default() -> Self {
        sketch!("Start with an empty store.")
    }
}

impl<M, T> Store<M, T> {
    #[spec(
        "Return the value for a live key. Missing slots, vacant slots and stale keys give None."
    )]
    pub fn get(&self, key: GenKey<M>) -> Option<&T> {
        sketch!("Look up the slot by index. Check the generation before borrowing the value.")
    }

    #[spec("The new key retrieves the inserted value. All other live keys keep their values.")]
    pub fn insert(&mut self, value: T) -> GenKey<M> {
        sketch!(
            "Never wrap a generation. Reuse a free slot or append one. Return its index and current generation."
        )
    }

    #[spec("A stale key returns None and changes nothing.")]
    #[ensures("Removing a live key returns its value and invalidates only that key.")]
    pub fn remove(&mut self, key: GenKey<M>) -> Option<T> {
        sketch! { r#"
            Check the key before touching the slot.
            Take its value and advance the generation before offering the slot for reuse.
        "# }
    }
}
