mod command;
mod job;

use std::ffi::OsString;
use std::io::{self, Write as _};
use std::iter;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use anyhow::{Result, bail};
use argmax::Command;
use crossbeam_channel::bounded;

use crate::exec::command::OutputBuffer;
use crate::exit_codes::{ExitCode, merge_exitcodes};
use crate::fmt::{FormatTemplate, Token};

use self::command::{execute_commands, handle_cmd_error};
pub use self::job::{batch, job};

/// Execution mode of the command
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Command is executed for each search result
    OneByOne,
    /// Command is run for a batch of results at once
    Batch,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommandSet {
    mode: ExecutionMode,
    commands: Vec<CommandTemplate>,
}

impl CommandSet {
    pub fn new<I, T, S>(input: I) -> Result<Self>
    where
        I: IntoIterator<Item = T>,
        T: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Ok(Self {
            mode: ExecutionMode::OneByOne,
            commands: input
                .into_iter()
                .map(|args| CommandTemplate::new(args, ExecutionMode::OneByOne))
                .collect::<Result<_>>()?,
        })
    }

    pub fn new_batch<I, T, S>(input: I) -> Result<Self>
    where
        I: IntoIterator<Item = T>,
        T: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Ok(Self {
            mode: ExecutionMode::Batch,
            commands: input
                .into_iter()
                .map(|args| {
                    let cmd = CommandTemplate::new(args, ExecutionMode::Batch)?;
                    if cmd.number_of_tokens() > 1 {
                        bail!("Only one placeholder allowed for batch commands");
                    }
                    Ok(cmd)
                })
                .collect::<Result<Vec<_>>>()?,
        })
    }

    pub fn in_batch_mode(&self) -> bool {
        self.mode == ExecutionMode::Batch
    }

    pub fn execute(
        &self,
        input: &Path,
        path_separator: Option<&str>,
        null_separator: bool,
        buffer_output: bool,
    ) -> ExitCode {
        let commands = self
            .commands
            .iter()
            .map(|c| c.generate(input, path_separator));
        execute_commands(commands, OutputBuffer::new(null_separator), buffer_output)
    }

    pub fn execute_batch<I>(
        &self,
        paths: I,
        limit: usize,
        path_separator: Option<&str>,
        threads: usize,
    ) -> ExitCode
    where
        I: Iterator<Item = PathBuf>,
    {
        let builders: io::Result<Vec<_>> = self
            .commands
            .iter()
            .map(|c| CommandBuilder::new(c, limit))
            .collect();

        match builders {
            Ok(mut builders) => {
                if threads > 1 {
                    execute_batch_parallel(&mut builders, paths, path_separator, threads)
                } else {
                    execute_batch_serial(&mut builders, paths, path_separator)
                }
            }
            Err(e) => handle_cmd_error(None, e),
        }
    }
}

/// Run batches one after another and stream their output directly.
fn execute_batch_serial<I>(
    builders: &mut [CommandBuilder],
    paths: I,
    path_separator: Option<&str>,
) -> ExitCode
where
    I: Iterator<Item = PathBuf>,
{
    for path in paths {
        for builder in builders.iter_mut() {
            match builder.push(&path, path_separator) {
                Ok(Some(mut cmd)) => {
                    if let Some(exit_code) = run_command_serial(&mut cmd, builder) {
                        return exit_code;
                    }
                }
                Ok(None) => {}
                Err(e) => return handle_cmd_error(Some(&builder.cmd), e),
            }
        }
    }

    for builder in builders.iter_mut() {
        match builder.take_command() {
            Ok(Some(mut cmd)) => {
                if let Some(exit_code) = run_command_serial(&mut cmd, builder) {
                    return exit_code;
                }
            }
            Ok(None) => {}
            Err(e) => return handle_cmd_error(Some(&builder.cmd), e),
        }
    }

    merge_exitcodes(builders.iter().map(|b| b.exit_code()))
}

fn run_command_serial(cmd: &mut Command, builder: &mut CommandBuilder) -> Option<ExitCode> {
    match cmd.status() {
        Ok(status) => {
            if !status.success() {
                builder.exit_code = ExitCode::GeneralError;
            }
            None
        }
        Err(e) => Some(handle_cmd_error(Some(cmd), e)),
    }
}

/// Run up to `threads` batches in parallel. The commands of each batch run in
/// order, and the output of each batch is buffered and written together when
/// the batch finishes, so outputs of different batches are not interleaved.
fn execute_batch_parallel<I>(
    builders: &mut [CommandBuilder],
    paths: I,
    path_separator: Option<&str>,
    threads: usize,
) -> ExitCode
where
    I: Iterator<Item = PathBuf>,
{
    // Limit the number of batches that are built but not yet started, so the
    // arguments of many batches are not all kept in memory at once.
    let (tx, rx) = bounded::<Vec<Command>>(threads);
    let aborted = AtomicBool::new(false);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let rx = rx.clone();
            let aborted = &aborted;
            handles.push(scope.spawn(move || {
                let mut exit_code = ExitCode::Success;
                while let Ok(commands) = rx.recv() {
                    // Stop taking queued batches after a spawn error, so the same
                    // error is not reported for every remaining batch.
                    if aborted.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut outputs = Vec::with_capacity(commands.len());
                    for mut cmd in commands {
                        if aborted.load(Ordering::Relaxed) {
                            break;
                        }
                        // Capture the output so it can be written together for
                        // this batch, without interleaving with other batches.
                        cmd.stdin(Stdio::null());
                        cmd.stdout(Stdio::piped());
                        cmd.stderr(Stdio::piped());
                        match cmd.output() {
                            Ok(output) => {
                                outputs.push((output.stdout, output.stderr));
                                if !output.status.success() {
                                    exit_code = ExitCode::GeneralError;
                                }
                            }
                            Err(err) => {
                                // Flush the output of the commands that already
                                // ran, then report the error once. The flag also
                                // stops the main thread from dispatching more
                                // batches and stops the remaining commands of
                                // this batch.
                                write_buffered_outputs(&outputs);
                                outputs.clear();
                                let error_code = if aborted.swap(true, Ordering::Relaxed) {
                                    ExitCode::GeneralError
                                } else {
                                    handle_cmd_error(Some(&cmd), err)
                                };
                                exit_code = merge_exitcodes([exit_code, error_code]);
                                break;
                            }
                        }
                    }
                    write_buffered_outputs(&outputs);
                    if aborted.load(Ordering::Relaxed) {
                        break;
                    }
                }
                exit_code
            }));
        }
        drop(rx);

        let mut dispatch_error = false;
        let mut args = Vec::with_capacity(builders.len());

        'dispatch: for path in paths {
            if aborted.load(Ordering::Relaxed) {
                dispatch_error = true;
                break 'dispatch;
            }
            args.clear();
            args.extend(
                builders
                    .iter()
                    .map(|builder| builder.path_arg.generate(&path, path_separator)),
            );
            if builders
                .iter()
                .zip(&args)
                .any(|(builder, arg)| builder.would_flush(arg))
            {
                match take_batch_commands(builders) {
                    Ok(commands) => {
                        if !commands.is_empty() && tx.send(commands).is_err() {
                            dispatch_error = true;
                            break 'dispatch;
                        }
                    }
                    Err((index, err)) => {
                        handle_cmd_error(Some(&builders[index].cmd), err);
                        aborted.store(true, Ordering::Relaxed);
                        dispatch_error = true;
                        break 'dispatch;
                    }
                }
            }
            for (builder, arg) in builders.iter_mut().zip(args.drain(..)) {
                if let Err(e) = builder.push_arg(arg) {
                    handle_cmd_error(Some(&builder.cmd), e);
                    aborted.store(true, Ordering::Relaxed);
                    dispatch_error = true;
                    break 'dispatch;
                }
            }
        }

        if !dispatch_error && !aborted.load(Ordering::Relaxed) {
            match take_batch_commands(builders) {
                Ok(commands) => {
                    if !commands.is_empty() && tx.send(commands).is_err() {
                        dispatch_error = true;
                    }
                }
                Err((index, err)) => {
                    handle_cmd_error(Some(&builders[index].cmd), err);
                    aborted.store(true, Ordering::Relaxed);
                    dispatch_error = true;
                }
            }
        }

        drop(tx);

        let exit_codes = handles.into_iter().map(|handle| handle.join().unwrap());
        let exit_code = merge_exitcodes(exit_codes);
        if dispatch_error {
            merge_exitcodes([exit_code, ExitCode::GeneralError])
        } else {
            exit_code
        }
    })
}

/// Take the current batch of every builder, in builder order. Returns the
/// index of the builder whose command could not be finished on error.
fn take_batch_commands(
    builders: &mut [CommandBuilder],
) -> Result<Vec<Command>, (usize, io::Error)> {
    let mut commands = Vec::with_capacity(builders.len());
    for (index, builder) in builders.iter_mut().enumerate() {
        match builder.take_command() {
            Ok(Some(cmd)) => commands.push(cmd),
            Ok(None) => {}
            Err(err) => return Err((index, err)),
        }
    }
    Ok(commands)
}

fn write_buffered_outputs(outputs: &[(Vec<u8>, Vec<u8>)]) {
    if outputs.is_empty() {
        return;
    }

    let stdout = io::stdout();
    let stderr = io::stderr();

    // Hold both locks while writing one batch, so that the output of
    // different batches is not interleaved.
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    for (stdout_bytes, stderr_bytes) in outputs {
        let _ = stdout.write_all(stdout_bytes);
        let _ = stderr.write_all(stderr_bytes);
    }
    let _ = stdout.flush();
    let _ = stderr.flush();
}

/// Represents a multi-exec command as it is built.
#[derive(Debug)]
struct CommandBuilder {
    pre_args: Vec<OsString>,
    path_arg: FormatTemplate,
    post_args: Vec<OsString>,
    cmd: Command,
    count: usize,
    limit: usize,
    exit_code: ExitCode,
}

impl CommandBuilder {
    fn new(template: &CommandTemplate, limit: usize) -> io::Result<Self> {
        let mut pre_args = vec![];
        let mut path_arg = None;
        let mut post_args = vec![];

        for arg in &template.args {
            if arg.has_tokens() {
                path_arg = Some(arg.clone());
            } else if path_arg.is_none() {
                pre_args.push(arg.generate("", None));
            } else {
                post_args.push(arg.generate("", None));
            }
        }

        let cmd = Self::new_command(&pre_args)?;

        Ok(Self {
            pre_args,
            path_arg: path_arg.unwrap(),
            post_args,
            cmd,
            count: 0,
            limit,
            exit_code: ExitCode::Success,
        })
    }

    fn new_command(pre_args: &[OsString]) -> io::Result<Command> {
        let mut cmd = Command::new(&pre_args[0]);
        cmd.stdin(Stdio::inherit());
        cmd.stdout(Stdio::inherit());
        cmd.stderr(Stdio::inherit());
        cmd.try_args(&pre_args[1..])?;
        Ok(cmd)
    }

    /// Add a path to the current batch. Returns a completed command if the
    /// current batch must be run before the path can be added.
    fn push(&mut self, path: &Path, separator: Option<&str>) -> io::Result<Option<Command>> {
        let mut finished = None;
        if self.limit > 0 && self.count >= self.limit {
            finished = self.take_command()?;
        }

        let arg = self.path_arg.generate(path, separator);
        if !self
            .cmd
            .args_would_fit(iter::once(&arg).chain(&self.post_args))
            && finished.is_none()
        {
            finished = self.take_command()?;
        }

        self.cmd.try_arg(arg)?;
        self.count += 1;
        Ok(finished)
    }

    /// Returns true if adding `arg` would exceed the batch limit or the
    /// maximum command-line size, so the current batch must be run first.
    fn would_flush(&self, arg: &OsString) -> bool {
        if self.count == 0 {
            return false;
        }
        if self.limit > 0 && self.count >= self.limit {
            return true;
        }
        !self
            .cmd
            .args_would_fit(iter::once(arg).chain(&self.post_args))
    }

    /// Add a path argument to the current batch. The caller must flush the
    /// batch first if `would_flush()` returns true.
    fn push_arg(&mut self, arg: OsString) -> io::Result<()> {
        self.cmd.try_arg(arg)?;
        self.count += 1;
        Ok(())
    }

    /// Take the current batch as a command, or `None` if the batch is empty.
    fn take_command(&mut self) -> io::Result<Option<Command>> {
        if self.count == 0 {
            return Ok(None);
        }

        self.cmd.try_args(&self.post_args)?;
        let cmd = std::mem::replace(&mut self.cmd, Self::new_command(&self.pre_args)?);
        self.count = 0;
        Ok(Some(cmd))
    }

    fn exit_code(&self) -> ExitCode {
        self.exit_code
    }
}

/// Represents a template that is utilized to generate command strings.
///
/// The template is meant to be coupled with an input in order to generate a command. The
/// `generate_and_execute()` method will be used to generate a command and execute it.
#[derive(Debug, Clone, PartialEq)]
struct CommandTemplate {
    args: Vec<FormatTemplate>,
}

impl CommandTemplate {
    fn new<I, S>(input: I, mode: ExecutionMode) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut args = Vec::new();
        let mut has_placeholder = false;

        for arg in input {
            let arg = arg.as_ref();

            let tmpl = FormatTemplate::parse(arg);
            has_placeholder |= tmpl.has_tokens();
            args.push(tmpl);
        }

        // We need to check that we have at least one argument, because if not
        // it will try to execute each file and directory it finds.
        //
        // Sadly, clap can't currently handle this for us, see
        // https://github.com/clap-rs/clap/issues/3542
        if args.is_empty() {
            bail!("No executable provided for --exec or --exec-batch");
        }

        // A placeholder as the executable is meaningful for `--exec` but never for `--exec-batch`.
        if mode == ExecutionMode::Batch && args[0].has_tokens() {
            bail!("First argument of --exec-batch must be a fixed executable, not a placeholder");
        }

        // If a placeholder token was not supplied, append one at the end of the command.
        if !has_placeholder {
            args.push(FormatTemplate::Tokens(vec![Token::Placeholder]));
        }

        Ok(Self { args })
    }

    fn number_of_tokens(&self) -> usize {
        self.args.iter().filter(|arg| arg.has_tokens()).count()
    }

    /// Generates and executes a command.
    ///
    /// Using the internal `args` field, and a supplied `input` variable, a `Command` will be
    /// build.
    fn generate(&self, input: &Path, path_separator: Option<&str>) -> io::Result<Command> {
        let mut cmd = Command::new(self.args[0].generate(input, path_separator));
        for arg in &self.args[1..] {
            cmd.try_arg(arg.generate(input, path_separator))?;
        }
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_str(template: &CommandTemplate, input: &str) -> Vec<String> {
        template
            .args
            .iter()
            .map(|arg| arg.generate(input, None).into_string().unwrap())
            .collect()
    }

    #[test]
    fn tokens_with_placeholder() {
        assert_eq!(
            CommandSet::new(vec![vec![&"echo", &"${SHELL}:"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Text("${SHELL}:".into()),
                        FormatTemplate::Tokens(vec![Token::Placeholder]),
                    ]
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_with_no_extension() {
        assert_eq!(
            CommandSet::new(vec![vec!["echo", "{.}"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Tokens(vec![Token::NoExt]),
                    ],
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_with_basename() {
        assert_eq!(
            CommandSet::new(vec![vec!["echo", "{/}"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Tokens(vec![Token::Basename]),
                    ],
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_with_parent() {
        assert_eq!(
            CommandSet::new(vec![vec!["echo", "{//}"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Tokens(vec![Token::Parent]),
                    ],
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_with_basename_no_extension() {
        assert_eq!(
            CommandSet::new(vec![vec!["echo", "{/.}"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Tokens(vec![Token::BasenameNoExt]),
                    ],
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_with_literal_braces() {
        let template =
            CommandTemplate::new(vec!["{{}}", "{{", "{.}}"], ExecutionMode::OneByOne).unwrap();
        assert_eq!(
            generate_str(&template, "foo"),
            vec!["{}", "{", "{.}", "foo"]
        );
    }

    #[test]
    fn tokens_with_literal_braces_and_placeholder() {
        let template =
            CommandTemplate::new(vec!["echo", "{{{},end}"], ExecutionMode::OneByOne).unwrap();
        assert_eq!(generate_str(&template, "foo"), vec!["echo", "{foo,end}"]);
    }

    #[test]
    fn tokens_multiple() {
        assert_eq!(
            CommandSet::new(vec![vec!["cp", "{}", "{/.}.ext"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("cp".into()),
                        FormatTemplate::Tokens(vec![Token::Placeholder]),
                        FormatTemplate::Tokens(vec![
                            Token::BasenameNoExt,
                            Token::Text(".ext".into())
                        ]),
                    ],
                }],
                mode: ExecutionMode::OneByOne,
            }
        );
    }

    #[test]
    fn tokens_single_batch() {
        assert_eq!(
            CommandSet::new_batch(vec![vec!["echo", "{.}"]]).unwrap(),
            CommandSet {
                commands: vec![CommandTemplate {
                    args: vec![
                        FormatTemplate::Text("echo".into()),
                        FormatTemplate::Tokens(vec![Token::NoExt]),
                    ],
                }],
                mode: ExecutionMode::Batch,
            }
        );
    }

    #[test]
    fn tokens_multiple_batch() {
        assert!(CommandSet::new_batch(vec![vec!["echo", "{.}", "{}"]]).is_err());
    }

    #[test]
    fn batch_builder_pushes_commands() {
        let template = CommandTemplate::new(vec!["echo", "{}"], ExecutionMode::Batch).unwrap();
        let mut builder = CommandBuilder::new(&template, 2).unwrap();

        assert!(builder.push(Path::new("a"), None).unwrap().is_none());
        assert!(builder.push(Path::new("b"), None).unwrap().is_none());
        let cmd = builder.push(Path::new("c"), None).unwrap().unwrap();
        let args: Vec<_> = cmd
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["a", "b"]);

        assert!(builder.push(Path::new("d"), None).unwrap().is_none());
        let cmd = builder.take_command().unwrap().unwrap();
        let args: Vec<_> = cmd
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["c", "d"]);
        assert!(builder.take_command().unwrap().is_none());
    }

    #[test]
    fn batch_commands_are_taken_in_builder_order() {
        let first =
            CommandTemplate::new(vec!["echo", "first", "{}"], ExecutionMode::Batch).unwrap();
        let second =
            CommandTemplate::new(vec!["echo", "second", "{}"], ExecutionMode::Batch).unwrap();
        let mut builders = [
            CommandBuilder::new(&first, 2).unwrap(),
            CommandBuilder::new(&second, 2).unwrap(),
        ];
        for builder in &mut builders {
            let arg = builder.path_arg.generate(Path::new("a"), None);
            builder.push_arg(arg).unwrap();
        }

        let commands = take_batch_commands(&mut builders).unwrap();
        let args: Vec<Vec<_>> = commands
            .iter()
            .map(|cmd| {
                cmd.get_args()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect()
            })
            .collect();
        assert_eq!(args, vec![vec!["first", "a"], vec!["second", "a"]]);
        assert!(take_batch_commands(&mut builders).unwrap().is_empty());
    }

    #[test]
    fn parallel_batch_command_order_is_preserved_with_shared_flush() {
        if cfg!(windows) {
            return;
        }

        use std::ffi::OsStr;

        fn args_fit(
            cmd: &Command,
            path_arg: &OsStr,
            post_args: &[String],
            path_count: usize,
        ) -> bool {
            let mut args = Vec::with_capacity(path_count + post_args.len());
            for _ in 0..path_count {
                args.push(path_arg);
            }
            args.extend(post_args.iter().map(OsStr::new));
            cmd.args_would_fit(args)
        }

        let output_dir = tempfile::tempdir().unwrap();
        let output_path = output_dir.path().join("order");
        let output_path = output_path.to_string_lossy().replace('\\', "/");
        let path = PathBuf::from(format!("0-{}", "path".repeat(2048)));

        let first_command = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            r#"sleep 0.1; printf 'first %s\n' "${2%%-*}" >> "$1""#.to_owned(),
            "sh".to_owned(),
            output_path.clone(),
            "{}".to_owned(),
        ];

        let mut second_command = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            r#"printf 'second %s\n' "${2%%-*}" >> "$1""#.to_owned(),
            "sh".to_owned(),
            output_path.clone(),
            "{}".to_owned(),
        ];
        let post_arg_start = second_command.len();

        let second_template = CommandTemplate::new(&second_command, ExecutionMode::Batch).unwrap();
        let second_builder = CommandBuilder::new(&second_template, 0).unwrap();
        let path_arg = second_builder.path_arg.generate(&path, None);

        // Scale the padding to the runner's effective ARG_MAX: one path fits,
        // but two paths force this command to flush before the other command.
        let padding = "x".repeat(4096);
        while args_fit(
            &second_builder.cmd,
            path_arg.as_os_str(),
            &second_command[post_arg_start..],
            2,
        ) {
            second_command.push(padding.clone());
            assert!(
                second_command.len() < 4096,
                "could not find test padding that triggers a one-command flush"
            );
        }
        assert!(
            args_fit(
                &second_builder.cmd,
                path_arg.as_os_str(),
                &second_command[post_arg_start..],
                1
            ),
            "one path plus post arguments should fit before the shared flush"
        );

        let paths = [path, PathBuf::from(format!("1-{}", "path".repeat(2048)))].into_iter();

        let commands = CommandSet::new_batch(vec![first_command, second_command]).unwrap();
        assert_eq!(ExitCode::Success, commands.execute_batch(paths, 0, None, 2));

        let output = std::fs::read_to_string(&output_path).unwrap();
        let lines = output.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 4, "unexpected output: {lines:?}");
        for index in ["0", "1"] {
            let first = format!("first {index}");
            let second = format!("second {index}");
            let first_pos = lines
                .iter()
                .position(|line| *line == first)
                .unwrap_or_else(|| panic!("missing {first:?} in {lines:?}"));
            let second_pos = lines
                .iter()
                .position(|line| *line == second)
                .unwrap_or_else(|| panic!("missing {second:?} in {lines:?}"));
            assert!(
                first_pos < second_pos,
                "commands in a batch must run in CLI order, got {lines:?}"
            );
        }
    }

    #[test]
    fn template_no_args() {
        assert!(
            CommandTemplate::new::<Vec<_>, &'static str>(vec![], ExecutionMode::OneByOne).is_err()
        );
    }

    #[test]
    fn command_set_no_args() {
        assert!(CommandSet::new(vec![vec!["echo"], vec![]]).is_err());
    }

    #[test]
    fn placeholder_as_executable_rejected() {
        assert!(CommandSet::new(vec![vec!["{}"]]).is_ok());
        assert!(CommandSet::new(vec![vec!["{/}", "arg"]]).is_ok());
        assert!(CommandSet::new_batch(vec![vec!["{}"]]).is_err());
    }

    #[test]
    fn generate_custom_path_separator() {
        let arg = FormatTemplate::Tokens(vec![Token::Placeholder]);
        macro_rules! check {
            ($input:expr, $expected:expr) => {
                assert_eq!(arg.generate($input, Some("#")), OsString::from($expected));
            };
        }

        check!("foo", "foo");
        check!("foo/bar", "foo#bar");
        check!("/foo/bar/baz", "#foo#bar#baz");
    }

    #[cfg(windows)]
    #[test]
    fn generate_custom_path_separator_windows() {
        let arg = FormatTemplate::Tokens(vec![Token::Placeholder]);
        macro_rules! check {
            ($input:expr, $expected:expr) => {
                assert_eq!(arg.generate($input, Some("#")), OsString::from($expected));
            };
        }

        // path starting with a drive letter
        check!(r"C:\foo\bar", "C:#foo#bar");
        // UNC path
        check!(r"\\server\share\path", "##server#share#path");
        // Drive Relative path - no separator after the colon omits the RootDir path component.
        // This is uncommon, but valid
        check!(r"C:foo\bar", "C:foo#bar");

        // forward slashes should get normalized and interpreted as separators
        check!("C:/foo/bar", "C:#foo#bar");
        check!("C:foo/bar", "C:foo#bar");

        // Rust does not interpret "//server/share" as a UNC path, but rather as a normal
        // absolute path that begins with RootDir, and the two slashes get combined together as
        // a single path separator during normalization.
        //check!("//server/share/path", "##server#share#path");
    }
}
