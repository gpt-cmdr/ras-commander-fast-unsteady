//! `FAST_UNSTEADY_PROFILE_REPEAT=N`: a profiling aid that repeats one `solve` N times in one
//! process, so a sampling profiler sees enough samples.
//!
//! The first N-1 results go to a directory this invocation creates beside `--out` and removes
//! when it is done. Only the last run writes `--out`, once, under the same rules as any solve. No
//! file this invocation did not create is ever removed.

use crate::omitted_outputs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub(crate) const REPEAT_ENV: &str = "FAST_UNSTEADY_PROFILE_REPEAT";

/// The number of runs asked for: 1 when the variable is not set.
pub(crate) fn repeat(value: Option<&str>) -> Result<usize, String> {
    let Some(value) = value else { return Ok(1) };
    value
        .trim()
        .parse()
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| format!("{REPEAT_ENV} needs an integer of at least 1, got {value:?}"))
}

/// A directory this process created, removed with its contents.
struct ScratchDir(PathBuf);

impl ScratchDir {
    /// Creates one beside `out`, so the repeated runs write to the volume the real one does.
    fn beside(out: &Path) -> std::io::Result<Self> {
        let parent = out.parent().filter(|p| !p.as_os_str().is_empty());
        let name = out.file_name().unwrap_or_default().to_string_lossy();
        for k in 0.. {
            let dir = parent
                .unwrap_or(Path::new("."))
                .join(format!(".{name}.profile-{}-{k}", std::process::id()));
            // `create_dir` fails on a name that exists, so the directory is this process's own.
            match std::fs::create_dir(&dir) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                made => return made.map(|()| Self(dir)),
            }
        }
        unreachable!("a free name exists")
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Whether a run finished with a result.
fn finished(code: ExitCode) -> bool {
    code == ExitCode::SUCCESS || code == ExitCode::from(omitted_outputs::WARNING_EXIT_CODE)
}

/// Runs `argv`, a `solve` command whose parsed `--out` is `out`, `repeat` times. `run` is told
/// whether its receipt is the one to publish.
pub(crate) fn run(
    argv: &[String],
    out: Option<&Path>,
    repeat: usize,
    run: impl Fn(&[String], bool) -> ExitCode,
) -> ExitCode {
    // Without a new `--out` the solve is refused, which one run says as well as many.
    let Some(out) = out.filter(|out| repeat > 1 && !out.exists()) else {
        return run(argv, true);
    };
    {
        let scratch = match ScratchDir::beside(out) {
            Ok(dir) => dir,
            Err(e) => {
                return crate::fail(1, format!("{REPEAT_ENV}: beside {}: {e}", out.display()));
            }
        };
        let at = argv
            .iter()
            .position(|a| a == "--out")
            .expect("--out was parsed")
            + 1;
        for k in 1..repeat {
            let dir = scratch.0.join(format!("run-{k}"));
            if let Err(e) = std::fs::create_dir(&dir) {
                return crate::fail(1, format!("{REPEAT_ENV}: {}: {e}", dir.display()));
            }
            let mut command = argv.to_vec();
            command[at] = dir
                .join(out.file_name().unwrap_or_default())
                .to_string_lossy()
                .into_owned();
            let code = run(&command, false);
            if !finished(code) {
                return code;
            }
            // One result at a time on the disk; the directory is this invocation's own.
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    run(argv, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fast-unsteady-profile-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    fn command(out: &Path) -> Vec<String> {
        ["solve", "in.hdf", "--out", out.to_str().unwrap()]
            .map(str::to_owned)
            .to_vec()
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn repeat_is_an_integer_of_at_least_one() {
        assert_eq!(repeat(None), Ok(1));
        assert_eq!(repeat(Some(" 3 ")), Ok(3));
        for bad in ["", "0", "-1", "1.5", "many"] {
            assert!(
                repeat(Some(bad)).unwrap_err().contains(REPEAT_ENV),
                "{bad:?}"
            );
        }
    }

    /// Each run writes a result, a record and a restart file. The files that were there before
    /// keep their contents, one result is published, and nothing else is left.
    #[test]
    fn repeats_publish_once_and_keep_the_files_they_did_not_write() {
        let dir = folder("publish");
        let out = dir.join("a.hdf");
        for name in ["b.hdf", "a.hdf.omitted_outputs.json", "a.p01.rst"] {
            std::fs::write(dir.join(name), "mine").unwrap();
        }
        let written = RefCell::new(Vec::new());
        let code = run(&command(&out), Some(&out), 4, |argv, publish| {
            let to = PathBuf::from(&argv[3]);
            assert!(!to.exists());
            assert_eq!(to.file_name(), out.file_name());
            std::fs::write(&to, "result").unwrap();
            if !publish {
                std::fs::write(to.with_file_name("a.hdf.omitted_outputs.json"), "x").unwrap();
                std::fs::write(to.with_file_name("a.p01.rst"), "x").unwrap();
            }
            written.borrow_mut().push((to, publish));
            ExitCode::from(omitted_outputs::WARNING_EXIT_CODE)
        });
        assert_eq!(code, ExitCode::from(omitted_outputs::WARNING_EXIT_CODE));
        let written = written.into_inner();
        assert_eq!(written.len(), 4);
        for (i, (to, publish)) in written.iter().enumerate() {
            assert_eq!(*publish, i == 3);
            assert_eq!(*to == out, i == 3, "{}", to.display());
        }
        assert_eq!(
            names(&dir),
            ["a.hdf", "a.hdf.omitted_outputs.json", "a.p01.rst", "b.hdf"]
        );
        for name in ["b.hdf", "a.hdf.omitted_outputs.json", "a.p01.rst"] {
            assert_eq!(std::fs::read_to_string(dir.join(name)).unwrap(), "mine");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_existing_result_or_a_failed_run_ends_the_repeats() {
        let dir = folder("stop");
        let out = dir.join("a.hdf");
        let runs = RefCell::new(0);
        let failing = |_: &[String], _| {
            *runs.borrow_mut() += 1;
            ExitCode::from(3)
        };
        assert_eq!(
            run(&command(&out), Some(&out), 5, failing),
            ExitCode::from(3)
        );
        assert_eq!(*runs.borrow(), 1);
        assert!(names(&dir).is_empty());

        std::fs::write(&out, "mine").unwrap();
        let only = |argv: &[String], publish| {
            assert!(publish && Path::new(&argv[3]) == out);
            ExitCode::from(1)
        };
        assert_eq!(run(&command(&out), Some(&out), 5, only), ExitCode::from(1));
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "mine");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
