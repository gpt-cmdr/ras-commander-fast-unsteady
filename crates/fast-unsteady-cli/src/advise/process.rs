//! A child process that ends: its output is read while it runs, and it is stopped when its time
//! is up.

use std::io::{ErrorKind, Read};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How often a running child is looked at.
const POLL: Duration = Duration::from_millis(20);
/// How long a child may take to end once it is killed, and its output to close once it has ended.
/// A process stuck in a driver outlives the signal, and one it started may hold the pipes open.
const GRACE: Duration = Duration::from_secs(2);

/// What a child left.
#[derive(Debug)]
pub struct Ended {
    /// `None` for a child that was stopped at its time limit.
    pub status: Option<ExitStatus>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// The bytes a pipe has given so far. A thread of its own reads them, so that a child never waits
/// for a full pipe.
struct Stream(mpsc::Receiver<Vec<u8>>);

impl Stream {
    fn of(pipe: Option<impl Read + Send + 'static>) -> Self {
        let (send, receive) = mpsc::channel();
        if let Some(mut pipe) = pipe {
            std::thread::spawn(move || {
                let mut buffer = vec![0; 1 << 16];
                loop {
                    match pipe.read(&mut buffer) {
                        Ok(0) => return,
                        Ok(n) if send.send(buffer[..n].to_vec()).is_ok() => {}
                        Err(e) if e.kind() == ErrorKind::Interrupted => {}
                        Ok(_) | Err(_) => return,
                    }
                }
            });
        }
        Self(receive)
    }

    /// The whole output, or what of it came before `until` when something holds the pipe open.
    fn collect(self, until: Instant) -> Vec<u8> {
        let mut bytes = Vec::new();
        loop {
            let left = until.saturating_duration_since(Instant::now());
            match self.0.recv_timeout(left) {
                Ok(chunk) if !left.is_zero() => bytes.extend(chunk),
                _ => return bytes,
            }
        }
    }
}

/// Wait for the end of `child` until `deadline`.
fn wait(child: &mut Child, deadline: Instant) -> std::io::Result<Option<ExitStatus>> {
    loop {
        let status = child.try_wait()?;
        if status.is_some() || Instant::now() >= deadline {
            return Ok(status);
        }
        std::thread::sleep(POLL);
    }
}

/// Run `command` with its output captured and no input. After `limit` it is killed and reaped.
pub fn run_within(command: &mut Command, limit: Duration) -> Result<Ended, String> {
    let deadline = Instant::now()
        .checked_add(limit)
        .ok_or("its time limit is beyond the clock")?;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("start: {e}"))?;
    let (stdout, stderr) = (
        Stream::of(child.stdout.take()),
        Stream::of(child.stderr.take()),
    );
    let status = wait(&mut child, deadline);
    if !matches!(status, Ok(Some(_))) {
        let _ = child.kill();
        let _ = wait(&mut child, Instant::now() + GRACE);
    }
    let until = Instant::now() + GRACE;
    let (stdout, stderr) = (stdout.collect(until), stderr.collect(until));
    Ok(Ended {
        status: status.map_err(|e| format!("wait: {e}"))?,
        stdout,
        stderr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Tells a copy of this test program what to do in [`child`].
    const ROLE: &str = "FAST_UNSTEADY_TEST_CHILD";
    /// The file that keeps a `linger` child waiting while it exists.
    const LEASH: &str = "FAST_UNSTEADY_TEST_LEASH";
    const FLOOD: usize = 1 << 20;
    /// How long a child waits that nobody stops: longer than any run below may take, however busy
    /// the machine is.
    const FOREVER: Duration = Duration::from_secs(300);

    fn copy(role: &str) -> Command {
        let mut command = Command::new(std::env::current_exe().unwrap());
        let name = "advise::process::tests::child";
        command
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(ROLE, role);
        command
    }

    /// Not a test of its own: what the processes started below do.
    #[test]
    fn child() {
        let role = std::env::var(ROLE).unwrap_or_default();
        match role.as_str() {
            "flood" => {
                let line = [b'x'; 1024];
                for _ in 0..FLOOD / line.len() {
                    std::io::stdout().write_all(&line).unwrap();
                    std::io::stderr().write_all(&line).unwrap();
                }
            }
            "stall" => {
                println!("pid {} waits", std::process::id());
                std::io::stdout().flush().unwrap();
                std::thread::sleep(FOREVER);
            }
            "leave" => {
                // The sleeper inherits the pipes and is to outlive its parent.
                #[allow(clippy::zombie_processes)]
                let _ = copy("linger").stdin(Stdio::null()).spawn().unwrap();
                println!("left one behind");
            }
            "linger" => {
                let leash = std::path::PathBuf::from(std::env::var_os(LEASH).unwrap());
                let started = Instant::now();
                while leash.exists() && started.elapsed() < FOREVER {
                    std::thread::sleep(POLL);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn more_output_than_a_pipe_holds_is_read() {
        let ended = run_within(&mut copy("flood"), FOREVER).unwrap();
        assert!(ended.status.unwrap().success());
        let sizes = [ended.stdout.len(), ended.stderr.len()];
        assert!(sizes.iter().all(|&n| n >= FLOOD), "{sizes:?}");
    }

    #[test]
    fn a_stalled_child_is_stopped_at_its_limit() {
        let started = Instant::now();
        // A busy machine may need more than the first limit to start the child.
        let said = [2, 10, 60].into_iter().find_map(|limit| {
            let ended = run_within(&mut copy("stall"), Duration::from_secs(limit)).unwrap();
            assert!(ended.status.is_none());
            let text = String::from_utf8(ended.stdout).unwrap();
            let (pid, _) = text.split_once("pid ")?.1.split_once(" waits")?;
            Some(pid.parse::<u32>().unwrap())
        });
        assert!(started.elapsed() < FOREVER);
        // What it said before is kept, and the process is gone.
        let pid = said.expect("the child never got to speak");
        #[cfg(target_os = "linux")]
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
        assert_ne!(pid, std::process::id());
    }

    #[test]
    fn a_pipe_held_open_by_another_process_does_not_hold_the_caller() {
        let name = format!("fast-unsteady-leash-{}", std::process::id());
        let leash = std::env::temp_dir().join(name);
        std::fs::write(&leash, "").unwrap();
        let started = Instant::now();
        let ended = run_within(copy("leave").env(LEASH, &leash), FOREVER);
        let waited = started.elapsed();
        // The process with the pipes goes only now.
        std::fs::remove_file(&leash).unwrap();
        assert!(waited < FOREVER);
        let ended = ended.unwrap();
        assert!(ended.status.unwrap().success());
        let text = String::from_utf8(ended.stdout).unwrap();
        assert!(text.contains("left one behind"), "{text}");
    }

    #[test]
    fn a_limit_beyond_the_clock_starts_nothing() {
        let e = run_within(&mut copy("flood"), Duration::from_secs(u64::MAX)).unwrap_err();
        assert!(e.contains("beyond the clock"));
        let missing = &mut Command::new("no-such-program-for-fast-unsteady");
        assert!(run_within(missing, Duration::from_secs(1)).is_err());
    }
}
