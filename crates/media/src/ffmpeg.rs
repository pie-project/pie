//! What this crate does not decode itself, by the `ffmpeg` installed beside
//! the server: HEVC, AV1, VP8 and VP9, in mp4, QuickTime, WebM, Matroska
//! and AVI. It runs as a child process that reads one file in a directory of
//! its own and nothing else: the container is named to it, so no playlist or
//! script is one, and only the containers and codings here are open to it.
//! Its processor time, its memory and what it writes are bounded.

use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use crate::front::Rgb8;

/// The seconds of processor time one run of it may take: a busy server's
/// clock says nothing of its work.
const LONGEST: &str = "300";
/// The signals a run past its time is ended by: at it, and a second later.
const SIGXCPU: i32 = 24;
const SIGKILL: i32 = 9;
/// How often it is looked at whether anyone still waits for one.
const GLANCE: Duration = Duration::from_millis(200);
/// The bytes it may allocate at once.
const MOST_ALLOC: &str = "268435456";
/// The most pixels of a picture, and pictures of a clip.
const MOST_PIXELS: usize = 8192 * 4352;
const MOST_PICTURES: u32 = 1 << 20;
const CODECS: &str = "h264,hevc,av1,libdav1d,libaom-av1,vp8,vp9,libvpx,libvpx-vp9,mpeg4,mpeg2video,mpeg1video,mjpeg,prores";

/// A clip in a directory of its own, gone with it.
#[derive(Debug)]
pub struct Clip {
    dir: PathBuf,
    container: &'static str,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    /// 0 where it states no time.
    pub fps: f64,
    /// Whether its file holds sound.
    pub sound: bool,
}

impl Drop for Clip {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Ends the child where its reader is done with it, whatever it was at.
struct Running(std::process::Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn private_dir() -> std::io::Result<PathBuf> {
    use std::hash::{BuildHasher, RandomState};
    let dir =
        std::env::temp_dir().join(format!("pie-clip-{:016x}", RandomState::new().hash_one(0)));
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    // (one that exists is another's: refused)
    builder.create(&dir)?;
    Ok(dir)
}

impl Clip {
    /// The clip of `bytes`, which open as the `container` it is told.
    ///
    /// # Errors
    ///
    /// No `ffmpeg` on the server's path, or a file it does not read.
    pub fn open(bytes: &[u8], container: &'static str, gone: &AtomicBool) -> Result<Clip, String> {
        let kept = |e: std::io::Error| format!("the clip could not be set down for `ffmpeg`: {e}");
        let mut clip = Clip {
            dir: private_dir().map_err(kept)?,
            container,
            width: 0,
            height: 0,
            count: 0,
            fps: 0.0,
            sound: false,
        };
        std::fs::write(clip.dir.join("clip"), bytes).map_err(kept)?;
        // Its packets, a line each, none decoded: `stream, dts, pts, ...`.
        let (mut count, mut tick) = (0u32, 0.0f64);
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        let list = ["-map", "0:v:0", "-c", "copy", "-f", "framecrc", "pipe:1"];
        clip.run(&list, gone, |out| {
            for line in out.lines() {
                let line = line.map_err(|e| e.to_string())?;
                if let Some(base) = line.strip_prefix("#tb 0: ") {
                    let (n, d) = base.split_once('/').unwrap_or((base, "1"));
                    tick = n.trim().parse().unwrap_or(0.0) / d.trim().parse().unwrap_or(1.0);
                }
                let shown = line
                    .split(',')
                    .nth(2)
                    .and_then(|pts| pts.trim().parse().ok());
                // (one before the first is cut out by its file)
                if let Some(pts) = shown.filter(|&pts: &i64| !line.starts_with('#') && pts >= 0) {
                    count += 1;
                    (first, last) = (first.min(pts), last.max(pts));
                }
                if count > MOST_PICTURES {
                    return Err(format!("a clip of over {MOST_PICTURES} pictures"));
                }
            }
            Ok(())
        })?;
        clip.count = count;
        if count > 1 && last > first && tick > 0.0 {
            clip.fps = f64::from(count - 1) / ((last - first) as f64 * tick);
        }
        // Its size upright, which only a decoded picture has.
        let mut size = (0, 0);
        clip.pictures(&[0], gone, &mut |_, rgb| {
            size = (rgb.w, rgb.h);
            Ok(())
        })?;
        (clip.width, clip.height) = size;
        let sound = [
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-frames:a",
            "1",
            "-f",
            "framecrc",
            "pipe:1",
        ];
        clip.sound = clip
            .run(&sound, gone, |out| {
                // (read to its end: a child whose output is shut fails)
                std::io::copy(out, &mut std::io::sink()).map_err(|e| e.to_string())?;
                Ok(())
            })
            .is_ok();
        Ok(clip)
    }

    /// The pictures shown at the places `wanted` holds (ascending, none
    /// twice), upright, each given `each` with its place.
    ///
    /// # Errors
    ///
    /// What `each` refuses, or pictures it does not decode.
    pub fn pictures(
        &self,
        wanted: &[u32],
        gone: &AtomicBool,
        each: &mut dyn FnMut(u32, Rgb8) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(last) = wanted.last() else {
            return Ok(());
        };
        let count = *last as usize + 1;
        let seconds = count as f64 / self.fps.max(1.0);
        crate::video::affordable(count, (self.width, self.height), seconds)?;
        let chosen: Vec<String> = wanted.iter().map(|n| format!("eq(n,{n})")).collect();
        let select = format!("select='{}'", chosen.join("+"));
        let many = wanted.len().to_string();
        let args = [
            "-map",
            "0:v:0",
            "-vf",
            &select,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &many,
            "-c:v",
            "ppm",
            "-pix_fmt",
            "rgb24",
            "-f",
            "image2pipe",
            "pipe:1",
        ];
        let mut given = 0;
        self.run(&args, gone, |out| {
            while let Some(rgb) = ppm(out)? {
                let place = *wanted
                    .get(given)
                    .ok_or("`ffmpeg` wrote more than was asked")?;
                given += 1;
                each(place, rgb)?;
            }
            Ok(())
        })?;
        if given != wanted.len() {
            return Err("some of the clip's pictures do not decode".into());
        }
        Ok(())
    }

    /// `ffmpeg` over the clip's pictures with `to`, what it writes read by
    /// `read`.
    fn run(
        &self,
        to: &[&str],
        gone: &AtomicBool,
        read: impl FnOnce(&mut BufReader<ChildStdout>) -> Result<(), String>,
    ) -> Result<(), String> {
        let said = self.dir.join("said");
        let failed = |e: std::io::Error| match e.kind() {
            std::io::ErrorKind::NotFound => {
                "it is read by `ffmpeg`, which is not installed on this server".to_string()
            }
            _ => format!("`ffmpeg` could not be run: {e}"),
        };
        let mut command = Command::new("ffmpeg");
        command
            .args(["-nostdin", "-hide_banner", "-v", "error", "-threads", "2"])
            .args(["-timelimit", LONGEST, "-max_alloc", MOST_ALLOC])
            .args([
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                self.container,
            ])
            .args([
                "-codec_whitelist",
                CODECS,
                "-f",
                self.container,
                "-i",
                "clip",
            ])
            .args(to)
            .current_dir(&self.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&said).map_err(|e| e.to_string())?);
        let mut child = Running(command.spawn().map_err(failed)?);
        let out = child.0.stdout.take().ok_or("`ffmpeg` has no output")?;
        // Its request gone, it is ended, which ends what is read of it.
        let (done, waits) = mpsc::channel::<()>();
        let (left, was) = std::thread::scope(|scope| {
            let child = &mut child;
            let watch = scope.spawn(move || {
                while waits.recv_timeout(GLANCE) == Err(mpsc::RecvTimeoutError::Timeout) {
                    if gone.load(Ordering::Relaxed) {
                        let _ = child.0.kill();
                        return true;
                    }
                }
                false
            });
            let mut out = BufReader::new(out);
            let was = read(&mut out);
            drop((out, done));
            (watch.join().unwrap_or(true), was)
        });
        if left {
            return Err("no one waits for the clip".into());
        }
        was?;
        let ended = child.0.wait().map_err(|e| e.to_string())?;
        if ended.success() {
            return Ok(());
        }
        // Its time ends it with a signal: it stops there, and says 255, or is
        // stopped where it stood. (Whoever left has returned above.)
        #[cfg(unix)]
        let signal = std::os::unix::process::ExitStatusExt::signal(&ended);
        #[cfg(not(unix))]
        let signal = None;
        match (ended.code(), signal) {
            (Some(255), _) | (_, Some(SIGXCPU)) => {
                return Err(format!(
                    "it took `ffmpeg` over {LONGEST} s of processor time"
                ));
            }
            (_, Some(SIGKILL)) => {
                return Err(format!(
                    "the system ended `ffmpeg`: it took over {LONGEST} s of processor time, or \
                     more memory than there is"
                ));
            }
            _ => {}
        }
        let mut why = String::new();
        if let Ok(file) = std::fs::File::open(&said) {
            let _ = file.take(400).read_to_string(&mut why);
        }
        let why = why.lines().next().unwrap_or("it says nothing");
        Err(format!("`ffmpeg` does not read it: {why}"))
    }
}

/// The next picture of a stream of binary PPMs; none at its end.
fn ppm(out: &mut impl BufRead) -> Result<Option<Rgb8>, String> {
    let malformed = "`ffmpeg` wrote no picture";
    if out.fill_buf().map_err(|e| e.to_string())?.is_empty() {
        return Ok(None);
    }
    let mut field = || -> Result<String, String> {
        let mut text = Vec::new();
        for byte in out.by_ref().bytes().take(16) {
            match byte.map_err(|e| e.to_string())? {
                b' ' | b'\n' => break,
                byte => text.push(byte),
            }
        }
        String::from_utf8(text).map_err(|_| malformed.into())
    };
    let head = [field()?, field()?, field()?, field()?];
    let side = |text: &str| text.parse::<u32>().map_err(|_| malformed.to_string());
    let (w, h) = (side(&head[1])?, side(&head[2])?);
    let pixels = (w as usize).saturating_mul(h as usize);
    if head[0] != "P6" || head[3] != "255" || pixels == 0 {
        return Err(malformed.into());
    }
    if pixels > MOST_PIXELS {
        return Err(format!("pictures of {w} x {h}"));
    }
    let mut data = vec![0; pixels * 3];
    // (one cut short is the end: how the child ended says why)
    if out.read_exact(&mut data).is_err() {
        return Ok(None);
    }
    Rgb8::new(h, w, data).map(Some).map_err(|e| e.to_string())
}
