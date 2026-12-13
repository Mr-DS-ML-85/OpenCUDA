//! Stream association — from `spec/re/libcublas.md` §8 and §12 only.
//!
//! `cublasSetStream_v2` is the **most-forwarded-to export in the library** (12 forwarders, §8), ahead
//! of every GEMM. That makes stream association the most cross-cutting operation in `libcublas`, and
//! §12 measured how it runs: test two global guards, load the global state pointer, read `+0x4`.

use crate::context::{Context, ContextError, PointerMode};

/// A stream handle, as far as the measurement supports. Opaque: nothing measured describes its
/// internals, and a null handle is meaningful (the `NULL` stream).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Stream(pub usize);

impl Stream {
    /// The `NULL` stream. cublas documents it as meaningful, and the reference accepts it.
    pub const NULL: Stream = Stream(0);

    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// §12: both global guards must be set before the state pointer is valid.
    Context(ContextError),
}

impl From<ContextError> for StreamError {
    fn from(e: ContextError) -> Self {
        StreamError::Context(e)
    }
}

/// The state associated with a stream. §12 shows `+0x4` is read on this path, so the pointer mode is
/// part of what `SetStream` observes — it is not a pure write.
#[derive(Copy, Clone, Debug)]
pub struct StreamBinding {
    pub stream: Stream,
    pub mode: PointerMode,
}

/// `cublasSetStream_v2`.
///
/// The measured path is: guards -> global state -> `cmp $0x1, 0x4(%rdi)` -> store the stream. So this
/// validates the context and **records the mode at the time of binding**, rather than reading it later
/// and possibly observing a different value.
pub fn set_stream(ctx: &Context, stream: Stream) -> Result<StreamBinding, StreamError> {
    ctx.ready()?;
    let mode = PointerMode::from_u32(ctx.raw_mode()).unwrap_or(PointerMode::Host);
    Ok(StreamBinding { stream, mode })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::PointerMode;

    #[test]
    fn set_stream_requires_an_initialised_context() {
        let c = Context::new();
        assert!(matches!(set_stream(&c, Stream::NULL), Err(StreamError::Context(_))));
    }

    #[test]
    fn null_stream_is_legal_and_not_an_error() {
        // A NULL stream is a real, documented choice for cublas, not an invalid handle.
        let c = Context::new();
        c.initialise();
        let b = set_stream(&c, Stream::NULL).unwrap();
        assert!(b.stream.is_null());
    }

    #[test]
    fn binding_records_the_mode_at_bind_time() {
        // §12: +0x4 is read on the SetStream path, so the value is observed there.
        let c = Context::new();
        c.initialise();
        c.set_mode(PointerMode::Device);
        let b = set_stream(&c, Stream(0x1000)).unwrap();
        assert_eq!(b.mode, PointerMode::Device);
        c.set_mode(PointerMode::Host);
        assert_eq!(b.mode, PointerMode::Device, "binding must not follow later changes");
    }
}
