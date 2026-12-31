use std::cell::{Ref, RefCell};

use crate::backend::{Buffer as _, GpuApi};
use crate::error::{Fault, Result};

pub const NIL: u32 = u32::MAX;

pub struct Binding<B: GpuApi> {
    buffer: B::Buffer,
    offset: u64,

    extent: u64,

    /// The first byte of the value this binding is a window of
    /// ([`Handles::window`]), its own offset where it is a value whole.
    origin: u64,

    /// The byte past that value's last: a backend that binds no two views
    /// of one buffer overlapping binds the value to here, not to its slab's
    /// end ([`Binding::end`]).
    end: u64,

    /// Whether a fire of other lanes binds it from past its value's first
    /// row ([`Handles::late`]).
    late: bool,

    /// The weight this binding only names, where the device holds none of
    /// its bytes here ([`Handles::name`]).
    names: Option<std::sync::Arc<str>>,
}

impl<B: GpuApi> Clone for Binding<B> {
    fn clone(&self) -> Self {
        Binding {
            buffer: self.buffer.clone(),
            offset: self.offset,
            extent: self.extent,
            origin: self.origin,
            end: self.end,
            late: self.late,
            names: self.names.clone(),
        }
    }
}

impl<B: GpuApi> Binding<B> {
    /// The reservation this binding lies in.
    #[must_use]
    pub fn buffer(&self) -> &B::Buffer {
        &self.buffer
    }

    /// The first `len` bytes this binding names, read back.
    pub fn read(&self, len: u64) -> Result<Vec<u8>> {
        let mut out = vec![0u8; usize::try_from(len).unwrap_or(usize::MAX)];
        self.buffer.read(self.offset, &mut out)?;
        Ok(out)
    }

    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The first byte of the value this binding windows: a fire's class
    /// region binds its rows of a value from the region's row offset, and a
    /// backend whose views start only at aligned bytes binds the value from
    /// here, whatever row the region starts at, and steps the kernel over
    /// the rows before it.
    #[must_use]
    pub fn origin(&self) -> u64 {
        self.origin
    }

    /// Whether it is a window another fire starts past its value's first
    /// row, whatever row this one starts it at: a load's bind walk builds
    /// what that fire binds it through ([`Handles::late`]).
    #[must_use]
    pub fn late(&self) -> bool {
        self.late
    }

    /// The bytes of the reservation from this binding's offset on.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        self.buffer.slab_size().saturating_sub(self.offset)
    }

    #[must_use]
    pub fn extent(&self) -> u64 {
        self.extent
    }

    /// The byte past the last of the value this binding is a window of
    /// (its own end where it is a value whole).
    #[must_use]
    pub fn end(&self) -> u64 {
        self.end
    }

    #[must_use]
    pub fn is_host(&self) -> bool {
        self.buffer.is_host()
    }

    #[must_use]
    pub fn slab_id(&self) -> u64 {
        self.buffer.slab_id()
    }
}

impl<B: GpuApi> std::fmt::Debug for Binding<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Binding")
            .field("offset", &self.offset)
            .finish()
    }
}

pub struct Handles<B: GpuApi> {
    rows: RefCell<Vec<Binding<B>>>,
    sealed: std::cell::Cell<usize>,
}

impl<B: GpuApi> Default for Handles<B> {
    fn default() -> Self {
        Handles {
            rows: RefCell::new(Vec::new()),
            sealed: std::cell::Cell::new(0),
        }
    }
}

impl<B: GpuApi> std::fmt::Debug for Handles<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handles")
            .field("rows", &self.rows.borrow().len())
            .field("sealed", &self.sealed.get())
            .finish()
    }
}

impl<B: GpuApi> Handles<B> {
    #[must_use]
    pub fn new() -> Handles<B> {
        Handles::default()
    }

    pub fn bind(&self, buffer: &B::Buffer, offset: u64, len: u64) -> Result<u32> {
        self.push(buffer, offset, len, None)
    }

    /// A handle that names weight `weight`, whose bytes the host holds: it
    /// tells the weight from the others, and no kernel reads it
    /// ([`Handles::bound`]).
    pub fn name(&self, buffer: &B::Buffer, offset: u64, len: u64, weight: &str) -> Result<u32> {
        self.push(buffer, offset, len, Some(weight.into()))
    }

    fn push(
        &self,
        buffer: &B::Buffer,
        offset: u64,
        len: u64,
        names: Option<std::sync::Arc<str>>,
    ) -> Result<u32> {
        buffer.span(offset, len)?;
        let mut rows = self.rows.borrow_mut();
        let at = rows.len();
        if at >= NIL as usize {
            return Err(Fault::Ceiling {
                what: "handles in one load",
                need: at as u64 + 1,
                have: u64::from(NIL),
            });
        }
        rows.push(Binding {
            buffer: buffer.clone(),
            offset,
            extent: len,
            origin: offset,
            end: offset + len,
            late: false,
            names,
        });
        Ok(at as u32)
    }

    pub fn read(&self, handle: u32, len: u64) -> Result<Vec<u8>> {
        self.bound(handle)?.read(len)
    }

    /// `len` bytes of `handle` from byte `skip`: a value of its own.
    pub fn cut(&self, handle: u32, skip: u64, len: u64) -> Result<u32> {
        self.cut_of(handle, skip, len, false)
    }

    /// `len` bytes of `handle` from byte `skip` as a window of it (a class
    /// region's rows of a fire's value): the binding keeps where the value
    /// starts ([`Binding::origin`]).
    pub fn window(&self, handle: u32, skip: u64, len: u64) -> Result<u32> {
        self.cut_of(handle, skip, len, true)
    }

    /// `handle` as a window that a fire of other lanes starts past its
    /// value's first row ([`Binding::late`]).
    #[must_use]
    pub fn late(&self, handle: u32) -> u32 {
        let mut rows = self.rows.borrow_mut();
        let at = rows.len();
        match rows.get(handle as usize).cloned() {
            Some(row) if at < NIL as usize => {
                rows.push(Binding { late: true, ..row });
                at as u32
            }
            _ => handle,
        }
    }

    fn cut_of(&self, handle: u32, skip: u64, len: u64, window: bool) -> Result<u32> {
        let (buffer, offset, origin, end, late, names) = {
            let rows = self.rows.borrow();
            let row = rows.get(handle as usize).ok_or_else(|| Fault::Unbound {
                what: format!("handle {handle}, which this load minted no row for"),
            })?;
            (
                row.buffer.clone(),
                row.offset,
                row.origin,
                row.end,
                row.late,
                row.names.clone(),
            )
        };
        let at_offset = offset.checked_add(skip).ok_or(Fault::Ceiling {
            what: "bytes of a device reservation",
            need: u64::MAX,
            have: offset,
        })?;
        let size = buffer.slab_size();
        match at_offset.checked_add(len) {
            Some(end) if end <= size => {}
            _ => {
                return Err(Fault::Ceiling {
                    what: "bytes of a device reservation",
                    need: at_offset.saturating_add(len),
                    have: size,
                });
            }
        }
        let mut rows = self.rows.borrow_mut();
        let at = rows.len();
        if at >= NIL as usize {
            return Err(Fault::Ceiling {
                what: "handles in one load",
                need: at as u64 + 1,
                have: u64::from(NIL),
            });
        }
        rows.push(Binding {
            buffer,
            offset: at_offset,
            extent: len,
            origin: if window { origin } else { at_offset },
            end: if window { end } else { at_offset + len },
            late: window && late,
            names,
        });
        Ok(at as u32)
    }

    /// Whether handles `a` and `b` bind the same bytes: one handle, or two
    /// minted over one place of one reservation, as an in-place cover's
    /// output and the input it overwrites are, each bound where the arena
    /// placed them both.
    #[must_use]
    pub fn same_place(&self, a: u32, b: u32) -> bool {
        a == b
            || match (self.get(a), self.get(b)) {
                (Some(a), Some(b)) => {
                    a.slab_id() == b.slab_id() && a.offset == b.offset && a.extent == b.extent
                }
                _ => false,
            }
    }

    #[must_use]
    pub fn get(&self, handle: u32) -> Option<Ref<'_, Binding<B>>> {
        if handle == NIL {
            return None;
        }
        let rows = self.rows.borrow();
        if handle as usize >= rows.len() {
            return None;
        }
        Some(Ref::map(rows, |rows| &rows[handle as usize]))
    }

    /// What `handle` binds, for a kernel or the host to read or write. One
    /// that only names a weight the host holds is refused by that weight: its
    /// bytes here are none of the weight's.
    pub fn bound(&self, handle: u32) -> Result<Ref<'_, Binding<B>>> {
        let binding = self.get(handle).ok_or_else(|| Fault::Unbound {
            what: format!("handle {handle}, which no row answers"),
        })?;
        if let Some(weight) = &binding.names {
            return Err(Fault::Unbound {
                what: format!(
                    "weight `{weight}`, which is streamed from the host: it is read through its \
                     cache's table, never as a plane"
                ),
            });
        }
        Ok(binding)
    }

    pub fn seal(&self) {
        if self.sealed.get() == 0 {
            self.sealed.set(self.rows.borrow().len());
        }
    }

    pub fn rewind(&self) {
        self.rows.borrow_mut().truncate(self.sealed.get());
    }

    /// Drops the rows past `len` (a mark of [`Handles::len`]), none sealed.
    pub fn rewind_to(&self, len: usize) {
        self.rows.borrow_mut().truncate(len.max(self.sealed.get()));
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.borrow().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.borrow().is_empty()
    }

    #[must_use]
    pub fn sealed(&self) -> usize {
        self.sealed.get()
    }
}

/// Whether argument `at` may start at byte `offset`: at a multiple of what the
/// device asks of a storage view (`minStorageBufferOffsetAlignment`), and of
/// the kernel's `element` bytes (0 where its binding is no array).
///
/// # Errors
///
/// Where it may not: the argument, the byte and what both ask.
pub fn view_start(
    at: usize,
    offset: u64,
    device: u64,
    element: u32,
) -> std::result::Result<(), String> {
    let element = u64::from(element);
    if offset.is_multiple_of(device.max(1)) && (element == 0 || offset.is_multiple_of(element)) {
        return Ok(());
    }
    Err(format!(
        "argument {at} binds a view from byte {offset}: this device starts one at a \
         multiple of {device} bytes, and the kernel's elements there are {element} bytes"
    ))
}

#[cfg(test)]
mod tests {
    use super::view_start;

    /// A view starts at a multiple of the device's own alignment and of the
    /// kernel's elements, whichever asks more, and the refusal names the
    /// argument, the byte and both.
    #[test]
    fn a_view_starts_where_the_device_and_the_kernel_s_elements_ask() {
        for (offset, device, element) in [(0, 256, 16), (256, 256, 2), (48, 16, 16), (8, 4, 0)] {
            assert_eq!(view_start(0, offset, device, element), Ok(()));
        }
        // (a row of 8 bytes on a device of 16, of 16 on one of 64, and a
        // 4 byte start under elements of 16 on a device that asks no more)
        for (offset, device, element) in [(8, 16, 2), (16, 64, 16), (4, 4, 16)] {
            let refused = view_start(3, offset, device, element).expect_err("off its start");
            for named in [
                "argument 3".to_string(),
                format!("byte {offset}:"),
                format!("multiple of {device} bytes"),
                format!("are {element} bytes"),
            ] {
                assert!(refused.contains(&named), "{refused}");
            }
        }
    }
}
