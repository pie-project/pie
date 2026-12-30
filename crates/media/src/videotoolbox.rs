#![allow(unsafe_code)]
//! H.264 by VideoToolbox, the encoder macOS ships: every picture of a clip as
//! Annex B, in order, as `mp4::mux_annexb` reads them.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use crate::color::rgb8_to_nv12_pitched;
use crate::y4m::frame_rate;

type Ref = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Time {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

/// `kCMTimeFlags_Valid`.
const VALID: u32 = 1;

type Coded = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, u32, Ref);

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: Ref;
    static kCFBooleanFalse: Ref;
    fn CFRelease(object: Ref);
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFArrayGetCount(array: Ref) -> isize;
    fn CFArrayGetValueAtIndex(array: Ref, at: isize) -> Ref;
    fn CFDictionaryGetValue(dictionary: Ref, key: Ref) -> Ref;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVImageBufferColorPrimaries_ITU_R_709_2: Ref;
    static kCVImageBufferTransferFunction_ITU_R_709_2: Ref;
    static kCVImageBufferYCbCrMatrix_ITU_R_601_4: Ref;
    fn CVPixelBufferCreate(
        allocator: Ref,
        width: usize,
        height: usize,
        format: u32,
        attributes: Ref,
        out: *mut Ref,
    ) -> i32;
    fn CVPixelBufferLockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferGetBaseAddressOfPlane(buffer: Ref, plane: usize) -> *mut u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(buffer: Ref, plane: usize) -> usize;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    static kCMSampleAttachmentKey_NotSync: Ref;
    fn CMSampleBufferGetDataBuffer(sample: Ref) -> Ref;
    fn CMSampleBufferGetFormatDescription(sample: Ref) -> Ref;
    fn CMSampleBufferGetSampleAttachmentsArray(sample: Ref, create: u8) -> Ref;
    fn CMBlockBufferGetDataLength(block: Ref) -> usize;
    fn CMBlockBufferCopyDataBytes(block: Ref, from: usize, bytes: usize, to: *mut u8) -> i32;
    fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        format: Ref,
        at: usize,
        set: *mut *const u8,
        bytes: *mut usize,
        count: *mut usize,
        length_bytes: *mut i32,
    ) -> i32;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTCompressionPropertyKey_AllowFrameReordering: Ref;
    static kVTCompressionPropertyKey_AverageBitRate: Ref;
    static kVTCompressionPropertyKey_ColorPrimaries: Ref;
    static kVTCompressionPropertyKey_ExpectedFrameRate: Ref;
    static kVTCompressionPropertyKey_MaxKeyFrameInterval: Ref;
    static kVTCompressionPropertyKey_ProfileLevel: Ref;
    static kVTCompressionPropertyKey_RealTime: Ref;
    static kVTCompressionPropertyKey_TransferFunction: Ref;
    static kVTCompressionPropertyKey_YCbCrMatrix: Ref;
    static kVTProfileLevel_H264_High_AutoLevel: Ref;
    fn VTCompressionSessionCreate(
        allocator: Ref,
        width: i32,
        height: i32,
        codec: u32,
        encoder: Ref,
        source: Ref,
        data_allocator: Ref,
        coded: Coded,
        context: *mut c_void,
        out: *mut Ref,
    ) -> i32;
    fn VTSessionSetProperty(session: Ref, key: Ref, value: Ref) -> i32;
    fn VTCompressionSessionEncodeFrame(
        session: Ref,
        picture: Ref,
        at: Time,
        lasts: Time,
        properties: Ref,
        frame: *mut c_void,
        flags: *mut u32,
    ) -> i32;
    fn VTCompressionSessionCompleteFrames(session: Ref, until: Time) -> i32;
    fn VTCompressionSessionInvalidate(session: Ref);
}

/// A Core Foundation object this module created, released once.
struct Owned(Ref);

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: a non-null object a `Create` function returned to `owned`.
        unsafe { CFRelease(self.0) }
    }
}

/// The object `out` holds after the create call `what` answered `status`.
fn owned(what: &str, status: i32, out: Ref) -> Result<Owned, String> {
    check(what, status)?;
    if out.is_null() {
        return Err(format!("mp4 (H.264): {what} returned nothing"));
    }
    Ok(Owned(out))
}

fn check(what: &str, status: i32) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("mp4 (H.264): {what} failed: {status}"))
    }
}

struct Session(Owned);

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: a live session; no callback runs once this returns.
        unsafe { VTCompressionSessionInvalidate(self.0.0) }
    }
}

type Pictures = Mutex<Vec<Option<Result<Vec<u8>, String>>>>;

/// Files the coded picture `frame` under its number.
unsafe extern "C" fn coded(
    pictures: *mut c_void,
    frame: *mut c_void,
    status: i32,
    _flags: u32,
    sample: Ref,
) {
    let picture = check("encoding a frame", status).and_then(|()| {
        if sample.is_null() {
            return Err("mp4 (H.264): the encoder dropped a frame".to_string());
        }
        // SAFETY: a coded sample, live for this call.
        unsafe { annexb(sample) }
    });
    // SAFETY: the `Pictures` the session was created over, which outlives it.
    let pictures = unsafe { &*pictures.cast::<Pictures>() };
    if let Ok(mut pictures) = pictures.lock()
        && let Some(slot) = pictures.get_mut(frame as usize)
    {
        *slot = Some(picture);
    }
}

/// `sample`'s NAL units behind start codes, its parameter sets before a sync
/// picture's.
///
/// # Safety
///
/// `sample` is a live `CMSampleBuffer` of one coded H.264 picture.
unsafe fn annexb(sample: Ref) -> Result<Vec<u8>, String> {
    const START: [u8; 4] = [0, 0, 0, 1];
    let mut out = Vec::new();
    // SAFETY: every object below belongs to `sample`, which is live; the
    // parameter sets are copied before the format goes with it.
    let coded = unsafe {
        let attached = CMSampleBufferGetSampleAttachmentsArray(sample, 0);
        let dependent = !attached.is_null()
            && CFArrayGetCount(attached) > 0
            && CFDictionaryGetValue(
                CFArrayGetValueAtIndex(attached, 0),
                kCMSampleAttachmentKey_NotSync,
            ) == kCFBooleanTrue;
        if !dependent {
            let format = CMSampleBufferGetFormatDescription(sample);
            let (mut at, mut sets) = (0, 1);
            while at < sets {
                let (mut set, mut bytes, mut length) = (null(), 0, 0);
                let status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                    format,
                    at,
                    &mut set,
                    &mut bytes,
                    &mut sets,
                    &mut length,
                );
                check("reading a parameter set", status)?;
                if length != 4 {
                    return Err(format!("mp4 (H.264): NAL lengths of {length} bytes"));
                }
                out.extend_from_slice(&START);
                out.extend_from_slice(std::slice::from_raw_parts(set, bytes));
                at += 1;
            }
        }
        let block = CMSampleBufferGetDataBuffer(sample);
        if block.is_null() {
            return Err("mp4 (H.264): a coded picture holds no data".to_string());
        }
        let mut coded = vec![0u8; CMBlockBufferGetDataLength(block)];
        let status = CMBlockBufferCopyDataBytes(block, 0, coded.len(), coded.as_mut_ptr());
        check("reading a coded picture", status)?;
        coded
    };
    let mut rest = &coded[..];
    while let Some((length, after)) = rest.split_first_chunk::<4>() {
        let bytes = u32::from_be_bytes(*length) as usize;
        let nal = after
            .get(..bytes)
            .ok_or("mp4 (H.264): a NAL unit runs past its picture")?;
        out.extend_from_slice(&START);
        out.extend_from_slice(nal);
        rest = &after[bytes..];
    }
    Ok(out)
}

/// The H.264 frame sizes VideoToolbox encodes: none it states. Apple's
/// documentation names no smallest or largest frame for a compression
/// session (`VTCompressionSessionCreate` takes "the pixel width of video
/// frames" and its height, and no key of `VTCopyVideoEncoderList`'s
/// encoder dictionaries states one), so a frame it cannot encode is refused
/// when it encodes, by the session's own error. `_device` is the CUDA
/// encoder's to read.
///
/// # Errors
///
/// None today: the signature is the CUDA encoder's.
pub fn h264_bounds(_device: usize) -> Result<super::Encodes, String> {
    Ok(super::Encodes::Any)
}

/// `count` RGB pictures as H.264 High, one Annex B picture each, none
/// reordered. `_device` is the CUDA encoder's to read.
///
/// # Errors
///
/// Odd dimensions, `rgb` of another length, or an encoder that refuses.
pub fn encode_h264(
    rgb: &[u8],
    width: u32,
    height: u32,
    count: u32,
    fps: f32,
    _device: usize,
) -> Result<Vec<Vec<u8>>, String> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(format!(
            "H.264 4:2:0 needs even dimensions; this handle is {width}x{height}"
        ));
    }
    let (w, h, n) = (width as usize, height as usize, count as usize);
    let frame_bytes = w * h * 3;
    if frame_bytes * n == 0 {
        return Err("mp4 (H.264): nothing to encode".to_string());
    }
    if rgb.len() != frame_bytes * n {
        return Err(format!(
            "mp4 (H.264): {} bytes for {n} frames of {width}x{height} (expected {})",
            rgb.len(),
            frame_bytes * n
        ));
    }
    let side = |side: u32| i32::try_from(side).map_err(|_| "mp4 (H.264): too large a picture");
    let (rate, ticks) = frame_rate(fps);
    let per_second = u64::from(rate) / u64::from(ticks.max(1));
    let bits =
        (u64::from(width) * u64::from(height) * u64::from(rate) / u64::from(ticks.max(1)) / 10)
            .clamp(200_000, 60_000_000);

    let pictures: Pictures = Mutex::new(vec![None; n]);
    let mut session = null();
    // SAFETY: `pictures` outlives the session, which is dropped below before
    // it is read; `coded` is the callback the header declares.
    let status = unsafe {
        VTCompressionSessionCreate(
            null(),
            side(width)?,
            side(height)?,
            u32::from_be_bytes(*b"avc1"),
            null(),
            null(),
            null(),
            coded,
            (&raw const pictures).cast_mut().cast(),
            &mut session,
        )
    };
    let session = Session(owned("opening VideoToolbox's encoder", status, session)?);
    let live = session.0.0;
    let number = |value: u64| {
        let value = value.cast_signed();
        // SAFETY: 4 is `kCFNumberSInt64Type`, the type `value` points at.
        let made = unsafe { CFNumberCreate(null(), 4, (&raw const value).cast()) };
        owned("making a number", 0, made)
    };
    let (bits, interval, expected) = (
        number(bits)?,
        number((per_second * 2).clamp(1, 250))?,
        number(per_second.max(1))?,
    );
    // SAFETY: the frameworks' own constants and the numbers above, all live.
    unsafe {
        for (key, value) in [
            (kVTCompressionPropertyKey_RealTime, kCFBooleanFalse),
            (
                kVTCompressionPropertyKey_AllowFrameReordering,
                kCFBooleanFalse,
            ),
            (
                kVTCompressionPropertyKey_ProfileLevel,
                kVTProfileLevel_H264_High_AutoLevel,
            ),
            (kVTCompressionPropertyKey_AverageBitRate, bits.0),
            (kVTCompressionPropertyKey_MaxKeyFrameInterval, interval.0),
            (kVTCompressionPropertyKey_ExpectedFrameRate, expected.0),
            (
                kVTCompressionPropertyKey_ColorPrimaries,
                kCVImageBufferColorPrimaries_ITU_R_709_2,
            ),
            (
                kVTCompressionPropertyKey_TransferFunction,
                kCVImageBufferTransferFunction_ITU_R_709_2,
            ),
            // `color`'s planes.
            (
                kVTCompressionPropertyKey_YCbCrMatrix,
                kCVImageBufferYCbCrMatrix_ITU_R_601_4,
            ),
        ] {
            check(
                "setting an encoder property",
                VTSessionSetProperty(live, key, value),
            )?;
        }
    }

    let time = |frame: usize| -> Result<Time, String> {
        Ok(Time {
            value: frame as i64 * i64::from(ticks),
            timescale: i32::try_from(rate).map_err(|_| "mp4 (H.264): too high a frame rate")?,
            flags: VALID,
            epoch: 0,
        })
    };
    let mut planes = vec![0u8; w * h * 3 / 2];
    for (frame, picture) in rgb.chunks_exact(frame_bytes).enumerate() {
        rgb8_to_nv12_pitched(picture, w, h, w, &mut planes);
        let mut buffer = null();
        // SAFETY: an out-parameter written once.
        let status = unsafe {
            CVPixelBufferCreate(
                null(),
                w,
                h,
                u32::from_be_bytes(*b"420v"),
                null(),
                &mut buffer,
            )
        };
        let buffer = owned("making a picture buffer", status, buffer)?;
        let (luma, chroma) = planes.split_at(w * h);
        // SAFETY: the buffer is this frame's own and locked; each plane holds
        // its rows of `w` bytes at the stride it states.
        unsafe {
            check(
                "locking a picture buffer",
                CVPixelBufferLockBaseAddress(buffer.0, 0),
            )?;
            for (plane, rows) in [luma, chroma].into_iter().enumerate() {
                let base = CVPixelBufferGetBaseAddressOfPlane(buffer.0, plane);
                let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer.0, plane);
                for (y, row) in rows.chunks_exact(w).enumerate() {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), base.add(y * stride), w);
                }
            }
            check(
                "unlocking a picture buffer",
                CVPixelBufferUnlockBaseAddress(buffer.0, 0),
            )?;
        }
        // SAFETY: the session retains the buffer; the frame's number rides as
        // the pointer `coded` reads back, never dereferenced.
        let status = unsafe {
            VTCompressionSessionEncodeFrame(
                live,
                buffer.0,
                time(frame)?,
                time(1)?,
                null(),
                std::ptr::without_provenance_mut(frame),
                null_mut(),
            )
        };
        check("submitting a frame", status)?;
    }
    let all = Time {
        value: 0,
        timescale: 0,
        flags: 0,
        epoch: 0,
    };
    // SAFETY: an invalid time completes every frame; each one's callback has
    // returned when this does.
    check("finishing the clip", unsafe {
        VTCompressionSessionCompleteFrames(live, all)
    })?;
    drop(session);
    let pictures = pictures
        .into_inner()
        .map_err(|_| "mp4 (H.264): the encoder's callback panicked")?;
    pictures
        .into_iter()
        .enumerate()
        .map(|(at, picture)| {
            picture.unwrap_or_else(|| Err(format!("mp4 (H.264): frame {at} never came back")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::encode_h264;
    use crate::mp4::{mux_annexb, nal_units};

    #[test]
    fn a_clip_comes_back_a_picture_a_frame() {
        let (w, h, n) = (64u32, 48u32, 60u32);
        let rgb: Vec<u8> = (0..w * h * 3 * n).map(|at| (at / 97 % 251) as u8).collect();
        let pictures = encode_h264(&rgb, w, h, n, 24.0, 0).expect("the clip encodes");
        assert_eq!(pictures.len(), n as usize);
        let kinds = |at: usize| -> Vec<u8> {
            nal_units(&pictures[at])
                .iter()
                .map(|nal| nal[0] & 0x1f)
                .collect()
        };
        assert!([7, 8, 5].iter().all(|kind| kinds(0).contains(kind)));
        assert!(kinds(1).contains(&1) && kinds(48).contains(&5));
        mux_annexb(w, h, 24.0, &pictures, None).expect("the pictures mux");
        assert!(encode_h264(&rgb, 63, h, n, 24.0, 0).is_err());
    }
}
